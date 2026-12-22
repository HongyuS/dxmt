#pragma once
#include <concepts>
#include <functional>
#include <type_traits>

namespace dxmt {

template <typename F, typename context>
concept CommandWithContext = requires(F f, context &ctx) {
  { f(ctx) } -> std::same_as<void>;
};

namespace impl {
template <typename context> struct CommandNode {
  void (*invoke)(CommandNode<context> *, context &) = nullptr;
  CommandNode<context> *next = nullptr;
};

template <typename context> struct NonTrivialCommandNode : CommandNode<context> {
  void (*destroy)(NonTrivialCommandNode<context> *) = nullptr;
  NonTrivialCommandNode<context> *next_destroy = nullptr;
};

template <typename context, typename F> struct TrivialLambdaCommand final : CommandNode<context> {
  F func;

  static void
  invoke_fn(CommandNode<context> *self, context &ctx) {
    std::invoke(static_cast<TrivialLambdaCommand *>(self)->func, ctx);
  }

  explicit TrivialLambdaCommand(F &&ff) :
      CommandNode<context>{&invoke_fn, nullptr},
      func(std::forward<F>(ff)) {}
  TrivialLambdaCommand(const TrivialLambdaCommand &) = delete;
  TrivialLambdaCommand &operator=(const TrivialLambdaCommand &) = delete;
};

template <typename context, typename F> struct NonTrivialLambdaCommand final : NonTrivialCommandNode<context> {
  F func;

  static void
  invoke_fn(CommandNode<context> *self, context &ctx) {
    std::invoke(static_cast<NonTrivialLambdaCommand *>(self)->func, ctx);
  }

  static void
  destroy_fn(NonTrivialCommandNode<context> *self) {
    static_cast<NonTrivialLambdaCommand *>(self)->~NonTrivialLambdaCommand();
  }

  explicit NonTrivialLambdaCommand(F &&ff) :
      NonTrivialCommandNode<context>{{&invoke_fn, nullptr}, &destroy_fn, nullptr},
      func(std::forward<F>(ff)) {}
  NonTrivialLambdaCommand(const NonTrivialLambdaCommand &) = delete;
  NonTrivialLambdaCommand &operator=(const NonTrivialLambdaCommand &) = delete;
};

template <typename value_t> struct LinkedListNode {
  value_t value;
  LinkedListNode *next;
};

} // namespace impl

template <typename Context> class CommandList {

  impl::CommandNode<Context> empty{};
  impl::CommandNode<Context> *list_end;
  impl::NonTrivialCommandNode<Context> destroy_empty{};
  impl::NonTrivialCommandNode<Context> *destroy_end;

  template <typename Fn>
  using command_node_t = std::conditional_t<
      std::is_trivially_destructible_v<Fn>,
      impl::TrivialLambdaCommand<Context, Fn>,
      impl::NonTrivialLambdaCommand<Context, Fn>>;

public:
  CommandList() : list_end(&empty), destroy_end(&destroy_empty) {}
  ~CommandList() {
    reset();
  }

  void
  reset() {
    impl::NonTrivialCommandNode<Context> *cur = destroy_empty.next_destroy;
    while (cur) {
      auto *next = cur->next_destroy;
      cur->destroy(cur);
      cur = next;
    }
    empty.next = nullptr;
    list_end = &empty;
    destroy_empty.next_destroy = nullptr;
    destroy_end = &destroy_empty;
  }

  CommandList(const CommandList &copy) = delete;
  CommandList(CommandList &&move) : list_end(&empty), destroy_end(&destroy_empty) {
    if (move.empty.next) {
      empty.next = move.empty.next;
      list_end = move.list_end;
      move.empty.next = nullptr;
      move.list_end = &move.empty;
    }
    if (move.destroy_empty.next_destroy) {
      destroy_empty.next_destroy = move.destroy_empty.next_destroy;
      destroy_end = move.destroy_end;
      move.destroy_empty.next_destroy = nullptr;
      move.destroy_end = &move.destroy_empty;
    }
  }

  CommandList &
  operator=(CommandList &&move) {
    if (this == &move)
      return *this;
    this->reset();
    if (move.empty.next) {
      empty.next = move.empty.next;
      list_end = move.list_end;
      move.empty.next = nullptr;
      move.list_end = &move.empty;
    }
    if (move.destroy_empty.next_destroy) {
      destroy_empty.next_destroy = move.destroy_empty.next_destroy;
      destroy_end = move.destroy_end;
      move.destroy_empty.next_destroy = nullptr;
      move.destroy_end = &move.destroy_empty;
    }
    return *this;
  }

  template <CommandWithContext<Context> Fn>
  constexpr unsigned
  calculateCommandSize() {
    using command_t = command_node_t<Fn>;
    return sizeof(command_t);
  }

  template <CommandWithContext<Context> Fn>
  unsigned
  emit(Fn &&cmd, void *buffer) {
    using command_t = command_node_t<Fn>;
    auto *cmd_h = new (buffer) command_t(std::forward<Fn>(cmd));
    list_end->next = cmd_h;
    list_end = cmd_h;
    if constexpr (!std::is_trivially_destructible_v<Fn>) {
      destroy_end->next_destroy = cmd_h;
      destroy_end = cmd_h;
    }
    return sizeof(command_t);
  }

  void
  append(CommandList &&list) {
    if (list.empty.next) {
      list_end->next = list.empty.next;
      list_end = list.list_end;
      list.empty.next = nullptr;
      list.list_end = &list.empty;
    }
    if (list.destroy_empty.next_destroy) {
      destroy_end->next_destroy = list.destroy_empty.next_destroy;
      destroy_end = list.destroy_end;
      list.destroy_empty.next_destroy = nullptr;
      list.destroy_end = &list.destroy_empty;
    }
  }

  void
  execute(Context &context) {
    impl::CommandNode<Context> *cur = empty.next;
    while (cur) {
      auto *next = cur->next;
      cur->invoke(cur, context);
      cur = next;
    }
  }
};

}; // namespace dxmt
