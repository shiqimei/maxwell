#include "lookup_policy.hpp"

#include <cassert>

using namespace mrl::lookup;

int main() {
  assert(propose({}, 7).empty());
  assert(propose({20, 21, 22}, 7).empty());
  assert(propose({20, 21, 23, 22, 20, 21, 23}, 0).empty());
  assert(propose({20, 21, 23, 22, 20, 21, 23}, 1) == Tokens{22});
  assert(propose({2, 3, 4, 5, 6, 3, 4, 5, 7, 2, 3, 4, 5}, 1) == Tokens{6});
  assert(propose({2, 3, 4, 5, 2, 3, 4, 6, 2, 3, 4}, 1) == Tokens{6});
  assert(propose({2, 2, 2, 2}, 7) == Tokens{2});
  Tokens long_history(4200, 7);
  long_history[0] = long_history[4197] = 8;
  long_history[1] = long_history[4198] = 9;
  assert(propose(long_history, 7).empty());

  auto check = [](Tokens draft, Tokens target, Tokens expected,
                  int accepted, int rejected, bool eos) {
    Stats s;
    Tokens ids;
    s.commit(ids, draft, target);
    assert(ids == expected);
    assert(s.rounds == 1 && s.proposed == static_cast<int>(draft.size()) && s.accepted == accepted);
    assert(s.rejected_rounds == rejected && s.eos == eos);
  };
  check({}, {5}, {5}, 0, 0, false);
  check({2, 3}, {2, 3, 4}, {2, 3, 4}, 2, 0, false);
  check({2, 3}, {4, 3, 9}, {4}, 0, 1, false);
  check({2, 3}, {2, 7, 9}, {2, 7}, 1, 1, false);
  check({2, 3}, {2, 1, 9}, {2}, 1, 0, true);
  check({2, 3}, {2, 3, 130073}, {2, 3}, 2, 0, true);
  check({2, 3}, {130073, 2, 3}, {}, 0, 0, true);
  try {
    check({2}, {3}, {}, 0, 0, false);
    return 1;
  } catch (const std::invalid_argument&) {}
  assert(read_prompts("benchmarks/lookup.ids", 130560).size() == 8);
}
