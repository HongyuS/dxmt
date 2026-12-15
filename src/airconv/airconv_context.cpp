#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/VersionTuple.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/Linker/Linker.h"
#include "llvm/Passes/StandardInstrumentations.h"
#include "llvm/Transforms/Scalar/LowerExpectIntrinsic.h"
#include "llvm/Transforms/Scalar/SimplifyCFG.h"
#include "llvm/Transforms/Scalar/SROA.h"
#include "llvm/Transforms/Scalar/EarlyCSE.h"
#include "llvm/Transforms/Scalar/GVN.h"
#include "llvm/Transforms/Scalar/LICM.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/Scalar/LoopUnrollPass.h"
#include "llvm/Transforms/Scalar/Reassociate.h"
#include "llvm/Transforms/IPO/AlwaysInliner.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/IPO/DeadArgumentElimination.h"
#include "llvm/Transforms/IPO/GlobalOpt.h"
#include "llvm/Transforms/IPO/SCCP.h"
#include "llvm/Transforms/IPO/Annotation2Metadata.h"
#include "llvm/Transforms/IPO/ForceFunctionAttrs.h"
#include "llvm/Transforms/IPO/InferFunctionAttrs.h"
#include "llvm/Transforms/Utils/Mem2Reg.h"

#include "airconv_context.hpp"

#include "air_msad.h"
#include "air_samplepos.h"
#include "air_tessellation.h"

#include "airconv_metal_target.hpp"
#include "transforms/lower_16bit_texread.hpp"
#include "transforms/simdgroup_implicit_membarrier.hpp"

using namespace llvm;

namespace dxmt {

void initializeModule(llvm::Module &M) {
  M.setSourceFileName("airconv_generated.metal");
  // Baseline for the platform we were built for; setup_metal_version() raises
  // the version along with the AIR version once the caller's is known.
  auto baseline = GetMetalTarget(SM50_SHADER_METAL_300);
  M.setTargetTriple(baseline.triple);
  M.setDataLayout(
    "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:"
    "64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-"
    "v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:"
    "16:32"
  );
  M.setSDKVersion(VersionTuple(baseline.os_major, baseline.os_minor));
  M.addModuleFlag(Module::ModFlagBehavior::Error, "wchar_size", 4);
  M.addModuleFlag(Module::ModFlagBehavior::Max, "frame-pointer", 2);
  M.addModuleFlag(Module::ModFlagBehavior::Max, "air.max_device_buffers", 31);
  M.addModuleFlag(Module::ModFlagBehavior::Max, "air.max_constant_buffers", 31);
  M.addModuleFlag(
    Module::ModFlagBehavior::Max, "air.max_threadgroup_buffers", 31
  );
  M.addModuleFlag(Module::ModFlagBehavior::Max, "air.max_textures", 128);
  M.addModuleFlag(
    Module::ModFlagBehavior::Max, "air.max_read_write_textures", 8
  );
  M.addModuleFlag(Module::ModFlagBehavior::Max, "air.max_samplers", 16);

};

static std::atomic_flag llvm_overwrite = false;

namespace {

/*
 * Restrict pre-raster strict FP (no contract/reassoc/arcp) to the backward
 * slice of SV_Position (and SV_ClipDistance) outputs only, so non-position
 * VS/HS/DS/GS math (normals, lighting, skinning, displacement) retains full
 * FMA contraction and fast AGX reciprocal.  Runs right after SROA and before
 * EarlyCSE/Reassociate/LICM/GVN/InstCombine so position-invariance math is
 * never reassociated or contracted differently across depth-prepass vs main.
 */
struct StrictPositionFPPass : public PassInfoMixin<StrictPositionFPPass> {
  static void collectStructField(
      Value *V, unsigned TargetField, SmallVectorImpl<Value *> &Worklist,
      SmallDenseSet<const Value *, 32> &VisitedStructVals
  ) {
    if (!V || !VisitedStructVals.insert(V).second)
      return;
    if (auto *IV = dyn_cast<InsertValueInst>(V)) {
      if (IV->getNumIndices() >= 1 && IV->getIndices()[0] == TargetField) {
        Worklist.push_back(IV->getInsertedValueOperand());
        return;
      }
      collectStructField(IV->getAggregateOperand(), TargetField, Worklist, VisitedStructVals);
      return;
    }
    if (auto *PN = dyn_cast<PHINode>(V)) {
      for (Value *Inc : PN->incoming_values())
        collectStructField(Inc, TargetField, Worklist, VisitedStructVals);
      return;
    }
    if (auto *SI = dyn_cast<SelectInst>(V)) {
      collectStructField(SI->getTrueValue(), TargetField, Worklist, VisitedStructVals);
      collectStructField(SI->getFalseValue(), TargetField, Worklist, VisitedStructVals);
      return;
    }
    Worklist.push_back(V);
  }

  static void collectAllocaStores(
      AllocaInst *AI, SmallVectorImpl<Value *> &Worklist,
      SmallDenseSet<const AllocaInst *, 16> &VisitedAllocas
  ) {
    if (!AI || !VisitedAllocas.insert(AI).second)
      return;
    SmallVector<Value *, 16> PtrWorklist;
    SmallDenseSet<const Value *, 32> VisitedPtrs;
    PtrWorklist.push_back(AI);
    VisitedPtrs.insert(AI);
    while (!PtrWorklist.empty()) {
      Value *P = PtrWorklist.pop_back_val();
      for (User *U : P->users()) {
        if (auto *SI = dyn_cast<StoreInst>(U)) {
          if (SI->getPointerOperand() == P)
            Worklist.push_back(SI->getValueOperand());
        } else if (isa<GetElementPtrInst>(U) || isa<BitCastInst>(U) || isa<AddrSpaceCastInst>(U) ||
                   isa<PHINode>(U) || isa<SelectInst>(U)) {
          if (VisitedPtrs.insert(U).second)
            PtrWorklist.push_back(U);
        }
      }
    }
  }

  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM) {
    Module *M = F.getParent();
    SmallVector<Value *, 32> Worklist;

    // 1. Vertex shader: trace backward from air.position / air.clip_distance return struct fields.
    if (auto *VertexMD = M->getNamedMetadata("air.vertex")) {
      SmallVector<unsigned, 4> PosFields;
      for (unsigned i = 0; i < VertexMD->getNumOperands(); i++) {
        MDNode *Entry = VertexMD->getOperand(i);
        if (Entry->getNumOperands() < 2)
          continue;
        auto *FnConst = dyn_cast_or_null<ConstantAsMetadata>(Entry->getOperand(0).get());
        if (!FnConst || FnConst->getValue() != &F)
          continue;
        auto *Outputs = dyn_cast_or_null<MDTuple>(Entry->getOperand(1).get());
        if (!Outputs)
          continue;
        for (unsigned oi = 0; oi < Outputs->getNumOperands(); oi++) {
          auto *OutTuple = dyn_cast_or_null<MDTuple>(Outputs->getOperand(oi).get());
          if (!OutTuple || OutTuple->getNumOperands() < 1)
            continue;
          auto *Kind = dyn_cast_or_null<MDString>(OutTuple->getOperand(0).get());
          if (!Kind)
            continue;
          StringRef S = Kind->getString();
          if (S == "air.position" || S == "air.clip_distance")
            PosFields.push_back(oi);
        }
      }
      if (!PosFields.empty()) {
        for (BasicBlock &BB : F) {
          if (auto *RI = dyn_cast<ReturnInst>(BB.getTerminator())) {
            if (Value *RV = RI->getReturnValue()) {
              for (unsigned FieldIdx : PosFields) {
                SmallDenseSet<const Value *, 32> VisitedStructVals;
                collectStructField(RV, FieldIdx, Worklist, VisitedStructVals);
              }
            }
          }
        }
      }
    }

    // 2. Mesh shader (DS / GS): trace backward from air.set_position_mesh / air.set_clip_distance_mesh.
    if (M->getNamedMetadata("air.mesh")) {
      for (BasicBlock &BB : F) {
        for (Instruction &I : BB) {
          auto *CI = dyn_cast<CallInst>(&I);
          if (!CI)
            continue;
          Function *Callee = CI->getCalledFunction();
          if (!Callee)
            continue;
          StringRef Name = Callee->getName();
          if (Name == "air.set_position_mesh" && CI->arg_size() >= 3) {
            Worklist.push_back(CI->getArgOperand(2));
          } else if (Name == "air.set_clip_distance_mesh" && CI->arg_size() >= 4) {
            Worklist.push_back(CI->getArgOperand(3));
          }
        }
      }
    }

    if (Worklist.empty())
      return PreservedAnalyses::all();

    bool Changed = false;
    SmallDenseSet<const Value *, 128> Visited;
    SmallDenseSet<const AllocaInst *, 16> VisitedAllocas;

    while (!Worklist.empty()) {
      Value *V = Worklist.pop_back_val();
      if (!V || !Visited.insert(V).second)
        continue;
      auto *I = dyn_cast<Instruction>(V);
      if (!I)
        continue;
      if (isa<FPMathOperator>(I)) {
        auto FMF = I->getFastMathFlags();
        if (FMF.allowContract() || FMF.allowReassoc() || FMF.allowReciprocal()) {
          FMF.setAllowContract(false);
          FMF.setAllowReassoc(false);
          FMF.setAllowReciprocal(false);
          I->copyFastMathFlags(FMF);
          Changed = true;
        }
      }
      if (auto *LI = dyn_cast<LoadInst>(I)) {
        if (auto *AI = dyn_cast<AllocaInst>(getUnderlyingObject(LI->getPointerOperand())))
          collectAllocaStores(AI, Worklist, VisitedAllocas);
      }
      for (Value *Op : I->operands()) {
        if (isa<Instruction>(Op))
          Worklist.push_back(Op);
      }
    }

    return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};

} // namespace

void
runOptimizationPasses(llvm::Module &M) {

  if (!llvm_overwrite.test_and_set()) {
    auto Map = cl::getRegisteredOptions();
    auto InfiniteLoopThreshold = Map["instcombine-infinite-loop-threshold"];
    if (InfiniteLoopThreshold) {
      reinterpret_cast<cl::opt<unsigned> *>(InfiniteLoopThreshold)->setValue(1000);
    }
  }

  // Following optimization passes are picked from default LLVM pipelines
  // An unoptimized shader can make PSO compilation take a very long time
  // But a full optimization pipeline is also too heavy
  // So we choose some passes that really matter to run

  // Create the analysis managers.
  // These must be declared in this order so that they are destroyed in the
  // correct order due to inter-analysis-manager references.
  LoopAnalysisManager LAM;
  FunctionAnalysisManager FAM;
  CGSCCAnalysisManager CGAM;
  ModuleAnalysisManager MAM;

  // Create the new pass manager builder.
  // Take a look at the PassBuilder constructor parameters for more
  // customization, e.g. specifying a TargetMachine or various debugging
  // options.
  llvm::PassInstrumentationCallbacks PIC;
  PassBuilder PB(nullptr, PipelineTuningOptions(), {}, &PIC);

  // Register all the basic analyses with the managers.
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);

  // llvm::StandardInstrumentations SI(true);
  // SI.registerCallbacks(PIC, &FAM);

  ModulePassManager MPM;

  // Convert @llvm.global.annotations to !annotation metadata.
  MPM.addPass(Annotation2MetadataPass());

  // Force any function attributes we want the rest of the pipeline to observe.
  MPM.addPass(ForceFunctionAttrsPass());
  // Do basic inference of function attributes from known properties of system
  // libraries and other oracles.
  MPM.addPass(InferFunctionAttrsPass());

  {
    // Create an early function pass manager to cleanup the output of the
    // frontend.
    FunctionPassManager EarlyFPM;
    // Lower llvm.expect to metadata before attempting transforms.
    // Compare/branch metadata may alter the behavior of passes like SimplifyCFG.
    EarlyFPM.addPass(LowerExpectIntrinsicPass());
    EarlyFPM.addPass(SimplifyCFGPass());
    EarlyFPM.addPass(SROAPass());
    // Restrict pre-raster strict FP to the SV_Position/SV_ClipDistance backward slice
    // before any algebraic or CSE passes can reassociate or contract position math.
    EarlyFPM.addPass(StrictPositionFPPass());
    // Insert implicit simdgroup barriers on TGSM store->load before EarlyCSE/GVN/LICM/DSE
    // so non-volatile addrspace(3) accesses cannot be folded or hoisted across intra-warp exchanges.
    EarlyFPM.addPass(air::SimdgroupImplicitMemBarrierPass());
    EarlyFPM.addPass(EarlyCSEPass());
    MPM.addPass(createModuleToFunctionPassAdaptor(std::move(EarlyFPM), true /* ? */));
  }

  MPM.addPass(AlwaysInlinerPass());
  MPM.addPass(IPSCCPPass());
  MPM.addPass(GlobalOptPass());
  MPM.addPass(createModuleToFunctionPassAdaptor(PromotePass()));
  MPM.addPass(DeadArgumentEliminationPass());

  {
    // Create a function pass pipeline to optimize after global optimizations.
    FunctionPassManager GlobalCleanupPM;
    GlobalCleanupPM.addPass(InstCombinePass());
    GlobalCleanupPM.addPass(SimplifyCFGPass(SimplifyCFGOptions().convertSwitchRangeToICmp(true)));
    GlobalCleanupPM.addPass(ReassociatePass());
    GlobalCleanupPM.addPass(createFunctionToLoopPassAdaptor(LICMPass(LICMOptions()), /*UseMemorySSA=*/true));
    // Bounded full unroll (no partial/runtime/peeling, max trip count 16) so small loops
    // over x[N] indexable temps expose constant indices for post-unroll SROA without bloating PSO compile time.
    GlobalCleanupPM.addPass(LoopUnrollPass(
        LoopUnrollOptions(/*OptLevel=*/2, /*OnlyWhenForced=*/false, /*ForgetSCEV=*/false)
            .setPartial(false)
            .setRuntime(false)
            .setPeeling(false)
            .setUpperBound(true)
            .setFullUnrollMaxCount(16)
    ));
    GlobalCleanupPM.addPass(SROAPass());
    // Re-run SimdgroupImplicitMemBarrierPass after unrolling (idempotent) to fence any
    // newly-exposed straight-line intra-warp TGSM store->load before GVN.
    GlobalCleanupPM.addPass(air::SimdgroupImplicitMemBarrierPass());
    GlobalCleanupPM.addPass(GVNPass());
    GlobalCleanupPM.addPass(InstCombinePass());
    GlobalCleanupPM.addPass(SimplifyCFGPass(SimplifyCFGOptions().convertSwitchRangeToICmp(true)));

    GlobalCleanupPM.addPass(air::Lower16BitTexReadPass());

    MPM.addPass(createModuleToFunctionPassAdaptor(std::move(GlobalCleanupPM), true /* ? */));
  }

  // MPM.addPass(VerifierPass());

  // Optimize the IR!
  MPM.run(M, MAM);
}

void
removeNamedMetadata(llvm::Module &M, StringRef Name) {
  if (auto MD = M.getNamedMetadata(Name)) {
    M.eraseNamedMetadata(MD);
  }
}

template<size_t N>
void linkShader(llvm::Module &M, const unsigned char (&bitcode)[N]) {
  auto buffer = MemoryBuffer::getMemBufferCopy(StringRef((const char *)bitcode, N));
  Expected<std::unique_ptr<Module>> modOrErr = parseBitcodeFile(buffer->getMemBufferRef(), M.getContext());

  if (!modOrErr) {
    // not expected to see this unless something really bad happened in compile time
    errs() << "Failed to parse air bitcode\n";
    return;
  }

  auto module = std::move(modOrErr.get());

  removeNamedMetadata(*module, "air.compile_options");
  removeNamedMetadata(*module, "air.version");
  removeNamedMetadata(*module, "air.language_version");
  removeNamedMetadata(*module, "air.source_file_name");
  removeNamedMetadata(*module, "llvm.ident");
  removeNamedMetadata(*module, "llvm.module.flags");

  llvm::Linker::linkModules(M, std::move(module), Linker::LinkOnlyNeeded);
};

void
linkMSAD(llvm::Module &M) {
  linkShader(M, air_msad);
}

void
linkSamplePos(llvm::Module &M) {
  linkShader(M, air_samplepos);
}

void
linkTessellation(llvm::Module &M) {
  linkShader(M, air_tessellation);
}

} // namespace dxmt