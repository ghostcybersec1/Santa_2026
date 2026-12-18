// Santa 2026. Construct integer DAGs, then allocate the calculator registers.
// Input per line: policy seed effort limit n_start n_target starts... targets...
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;
using I = int64_t;
struct Puzzle {
    I limit;
    vector<I> start, goal;
};
struct Op {
    I v, a, b;
    char op;
};
struct Ins {
    char op;
    int a, b, d;
};
using Program = vector<Ins>;
struct Graph {
    vector<Op> nodes;
    unordered_map<I, int> pos;
    Graph(const Puzzle &p) {
        for (I x : p.start)
            add({x, 0, 0, 's'});
    }
    void add(Op z) {
        if (pos.emplace(z.v, int(nodes.size())).second)
            nodes.push_back(z);
    }
    bool has(I x) const { return pos.count(x); }
    int idx(I x) const { return pos.at(x); }
    void trim(const Puzzle &p) {
        vector<char> keep(nodes.size(), false);
        for (I t : p.goal)
            keep[idx(t)] = true;
        for (int i = int(nodes.size()) - 1; i >= 0; --i)
            if (keep[i] && nodes[i].op != 's') {
                keep[idx(nodes[i].a)] = keep[idx(nodes[i].b)] = true;
            }
        Graph clean(p);
        for (size_t i = 0; i < nodes.size(); ++i)
            if (keep[i])
                clean.add(nodes[i]);
        *this = move(clean);
    }
};

static uint64_t mix(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Open-addressed index of the cheapest zero- or one-step recipes.
struct Bank {
    I limit;
    vector<I> live;
    vector<Op> h;
    vector<int> table;
    explicit Bank(I cap) : limit(cap), table(4096, -1) { h.reserve(4096); }
    int slot(I v) const {
        int mask = int(table.size()) - 1, k = mix(v) & mask;
        while (table[k] >= 0 && h[table[k]].v != v)
            k = (k + 1) & mask;
        return k;
    }
    int cost(I x) const {
        int j = table[slot(x)];
        return j < 0 ? 2 : int(h[j].op != 's');
    }
    void put(Op z) {
        int k = slot(z.v);
        if (table[k] >= 0) {
            if (z.op == 's')
                h[table[k]] = z;
            return;
        }
        table[k] = int(h.size());
        h.push_back(z);
        if (h.size() * 2 >= table.size()) {
            table.assign(table.size() * 2, -1);
            for (int i = 0; i < int(h.size()); ++i)
                table[slot(h[i].v)] = i;
        }
    }
    void insert(I x) {
        if (!cost(x))
            return;
        put({x, 0, 0, 's'});
        live.push_back(x);
        for (I v : live) {
            I a = max(x, v), b = min(x, v);
            if (a + b <= limit)
                put({a + b, a, b, '+'});
            if (a > b)
                put({a - b, a, b, '-'});
            if (a <= limit / b)
                put({a * b, a, b, '*'});
            if (a % b == 0)
                put({a / b, a, b, '/'});
        }
    }
    void emit(Graph &g, I x) const {
        if (g.has(x))
            return;
        int i = table[slot(x)];
        if (i < 0 || h[i].op == 's')
            throw logic_error("unavailable operand");
        g.add(h[i]);
    }
    // Complete x with two leaves already available in the one-step table.
    bool meet(I x, I a, Op &answer) const {
        auto test = [&](I v, I l, I r, char op) {
            if (cost(v) > 1)
                return false;
            answer = {x, l, r, op};
            return true;
        };
        if (x > a && test(x - a, x - a, a, '+'))
            return true;
        if (a > x && test(a - x, a, a - x, '-'))
            return true;
        if (x + a <= limit && test(x + a, x + a, a, '-'))
            return true;
        if (a > 1 && x % a == 0 && test(x / a, x / a, a, '*'))
            return true;
        if (a > x && a % x == 0 && test(a / x, a, a / x, '/'))
            return true;
        return a > 1 && a <= limit / x && test(a * x, a * x, a, '/');
    }
    bool two(I x, Op &z) const {
        for (I a : live)
            if (meet(x, a, z))
                return true;
        // An intermediate can be used twice.
        if (!(x & 1) && cost(x / 2) <= 1) {
            z = {x, x / 2, x / 2, '+'};
            return true;
        }
        I root = I(sqrt(double(x)));
        if (root * root == x && cost(root) <= 1) {
            z = {x, root, root, '*'};
            return true;
        }
        return false;
    }
};

struct Policy {
    int seed_size, max_bank, order;
    double rate, noise;
    int preference;
};
const vector<Policy> policies = {
    {6, 34, 0, 6.0, 0.14, 0}, {9, 40, 0, 3.8, 0.30, 1}, {7, 41, 0, 3.5, 0.18, 2},
    {5, 35, 0, 3.5, 0.28, 3}, {6, 41, 0, 3.8, 0.24, 5}, {6, 37, 2, 4.0, 0.26, 6},
    {6, 38, 0, 5.4, 0.20, 3}, {6, 34, 0, 3.1, 0.35, 0}, {7, 38, 0, 4.1, 0.24, 3},
    {8, 39, 0, 4.4, 0.36, 8}, {6, 37, 0, 3.7, 0.30, 9}, {6, 41, 0, 4.8, 0.40, 10}};
struct Split {
    I b, q, r;
    bool above;
    double score;
};
struct Search {
    const Puzzle &p;
    Policy policy;
    mt19937_64 rng;
    int effort;
    bool polishing = false;
    double noise() { return double(rng() >> 11) * 0x1p-53; }
    Search(const Puzzle &p, int pol, uint64_t seed, int effort)
        : p(p), policy(policies.at(pol)), rng(seed), effort(effort) {}
    void seed(Graph &g) {
        I x = p.start.front();
        g.add({1, x, x, '/'});
        I limit = min(p.limit, I(policy.seed_size));
        for (I a = 2; a <= limit; ++a) {
            if (g.has(a))
                continue;
            if (policy.preference == 2 && a >= 7 && a % 2 == 0)
                continue;
            if (policy.preference == 3 && a >= 6 && a % 3 == 0)
                continue;
            bool ok = false;
            for (auto z : g.nodes) {
                I b = z.v;
                if (b > a && g.has(b - a)) {
                    g.add({a, b, b - a, '-'});
                    ok = true;
                    break;
                }
                if (a > b && g.has(a - b)) {
                    g.add({a, b, a - b, '+'});
                    ok = true;
                    break;
                }
            }
            if (!ok)
                throw logic_error("seed error");
        }
        // Each dictionary shape puts different values in reach. Unused
        // setup operations disappear in the backwards liveness pass.
        if (policy.preference == 1) {
            for (I a : {5, 7, 9, 10, 31, 77, 81, 100, 493}) {
                if (g.has(a) && a <= p.limit / a)
                    g.add({a * a, a, a, '*'});
            }
        }
        if (policy.preference == 8 || policy.preference == 10) {
            I a = policy.preference == 8 ? 5 : p.start.back();
            for (int i = 0; i < 10 && g.has(a); ++i) {
                I b = policy.preference == 8 ? (i % 3 == 1 ? 3 : 5) : (i % 2 == 0 ? 3 : 2);
                if (!g.has(b) || a > min<I>(10000000, p.limit) / b)
                    break;
                g.add({a * b, a, b, '*'});
                a *= b;
                if (i % 3 == 1) {
                    g.add({a - 1, a, 1, '-'});
                    --a;
                }
            }
        }
        if (policy.preference >= 4 && policy.preference <= 7) {
            I a = max<I>(p.start.back(), 5);
            int count = (policy.preference == 5 ? 14 : (policy.preference == 6 ? 4 : 9));
            for (int i = 0; i < count; ++i) {
                I b = (i % 4 == 1 ? a : g.nodes[rng() % g.nodes.size()].v);
                if (a > min<I>(p.limit, 40000000) / b || b <= 1) {
                    a = g.nodes[rng() % g.nodes.size()].v;
                    b = I(2 + rng() % 4);
                }
                if (g.has(a) && g.has(b) && a <= p.limit / b && a * b < 500000000) {
                    g.add({a * b, a, b, '*'});
                    a *= b;
                    if (i % 3 == 2 && a > 3) {
                        g.add({a - 1, a, 1, '-'});
                        --a;
                    }
                }
            }
        }
        if (policy.preference == 2 || policy.preference == 3) {
            I a = p.start.back(), b = policy.preference == 2 ? 5 : 3;
            if (!g.has(b))
                return;
            for (int i = 0; i < 8; ++i) {
                if (a > p.limit / b || a * b > 1000000000)
                    break;
                g.add({a * b, a, b, '*'});
                a *= b;
                b = (i % 2 == 0) ? p.start.front() : I(5);
                if (!g.has(b))
                    break;
            }
        }
    }

    static int bits(I x) { return 64 - __builtin_clzll(x); }
    // Build x from the current bank. Signed product corrections are ranked
    // by the number of new instructions for both operands and the correction.
    void make(Graph &g, const Bank &B, I x, int depth = 0) {
        if (g.has(x))
            return;
        if (depth > 100)
            throw logic_error("recursion limit");
        if (B.cost(x) < 2) {
            B.emit(g, x);
            return;
        }
        Op z{};
        if (B.two(x, z)) {
            B.emit(g, z.a);
            B.emit(g, z.b);
            g.add(z);
            return;
        }
        const int lbits = bits(B.live.size());
        double knee = 2 * lbits - 2;
        auto estimate = [&](I v, int price) {
            if (price <= 1)
                return double(price);
            return 2. + max(0., (bits(v) - knee) / policy.rate);
        };
        double best = 1e9;
        Split pick{};
        vector<Split> options;
        options.reserve(128);
        auto consider = [&](I b, I q, I r, bool above, int bc) {
            if (q <= 0 || q >= x || r >= x || (q == 1 && r > x / 8))
                return;
            int qc = q == 1 ? 0 : B.cost(q), rc = r ? B.cost(r) : 0;
            double c = bc + estimate(q, qc) + estimate(r, rc) + (q == 1 ? 0 : 1) + (r ? 1 : 0);
            if (c > best + 0.65)
                return;
            if (c < best)
                best = c;
            options.push_back({b, q, r, above, c});
        };
        for (auto a : B.h) {
            I b = a.v;
            int bc = a.op != 's';
            if (b < 2 || b >= 2 * x)
                continue;
            if (b > x) {
                consider(b, 1, b - x, true, bc);
                continue;
            }
            I q = x / b, r = x - q * b;
            consider(b, q, r, false, bc);
            if (r && x <= p.limit - (b - r))
                consider(b, q + 1, b - r, true, bc);
        }
        if (best > 3.0) {
            for (auto &a : B.h)
                if (a.op != 's' && B.meet(x, a.v, z)) {
                    B.emit(g, z.a);
                    B.emit(g, z.b);
                    g.add(z);
                    return;
                }
            // An outer live operand permits a nested two-step finish.
            if (bits(x) <= 4 * lbits + 4) {
                for (I a : B.live) {
                    I cand[5] = {x > a ? x - a : a - x, x + a, x % a == 0 ? x / a : 0,
                                 a % x == 0 ? a / x : 0, x <= p.limit / a ? x * a : 0};
                    for (int i = 0; i < 5; ++i) {
                        I u = cand[i];
                        if (!u || u > p.limit || u == x || !B.two(u, z))
                            continue;
                        B.emit(g, z.a);
                        B.emit(g, z.b);
                        g.add(z);
                        if (i == 0)
                            g.add(a < x ? Op{x, u, a, '+'} : Op{x, a, u, '-'});
                        if (i == 1)
                            g.add({x, u, a, '-'});
                        if (i == 2)
                            g.add({x, u, a, '*'});
                        if (i == 3)
                            g.add({x, a, u, '/'});
                        if (i == 4)
                            g.add({x, u, a, '/'});
                        return;
                    }
                }
            }
        }
        // Refine the promising splits using exact two-step reachability.
        double refined = 1e9;
        auto price = [&](I v) -> double {
            if (!v || v == 1)
                return 0.;
            int c = B.cost(v);
            if (c < 2)
                return c;
            if (bits(v) <= 3 * lbits + 7 && B.two(v, z))
                return 2.;
            return 3. + max(0., (bits(v) - 3 * lbits - 1) / policy.rate);
        };
        vector<Split> ranked;
        bool lookahead = effort && !depth && (!polishing || B.live.size() < 95);
        for (auto opt : options) {
            if (opt.score > best + 0.65)
                continue;
            auto [b, q, r, above, score] = opt;
            double c =
                B.cost(b) + (q != 1) + (r != 0) + price(q) + price(r) + noise() * policy.noise;
            if (c < refined) {
                refined = c;
                pick = opt;
            }
            if (lookahead) {
                opt.score = c;
                ranked.push_back(opt);
            }
        }
        // Look for a cheap correction to a square, even if the root
        // itself is absent. Its construction only has to be paid once.
        I root = I(sqrt(double(x)));
        I sq = 0;
        for (I a = max<I>(2, root - 1); a <= root + 1 && a * a <= p.limit; ++a) {
            I r = abs(x - a * a);
            if (a >= x || r >= x)
                continue;
            double c = 1 + price(a) + (r ? 1 + price(r) : 0);
            if (c + .05 < refined) {
                refined = c;
                sq = a;
            }
        }
        auto emit = [&](Graph &out, Split opt, I a) {
            if (a) {
                make(out, B, a, depth + 1);
                out.add({a * a, a, a, '*'});
                I r = abs(x - a * a);
                if (r) {
                    make(out, B, r, depth + 1);
                    out.add({x, a * a, r, x > a * a ? '+' : '-'});
                }
                return;
            }
            if (!opt.b)
                throw logic_error("no split");
            auto [b, q, r, above, score] = opt;
            B.emit(out, b);
            if (q != 1)
                make(out, B, q, depth + 1);
            I prod = b * q;
            if (q != 1)
                out.add({prod, b, q, '*'});
            if (r) {
                make(out, B, r, depth + 1);
                out.add({x, prod, r, above ? '-' : '+'});
            }
        };
        if (!lookahead || refined <= 4 || ranked.size() < 2) {
            emit(g, pick, sq);
            return;
        }
        int width = min(int(ranked.size()), polishing ? 3 : 5);
        partial_sort(ranked.begin(), ranked.begin() + width, ranked.end(),
                     [](const Split &a, const Split &b) { return a.score < b.score; });
        Graph best_plan = g;
        emit(best_plan, pick, sq);
        // Compare actual new DAG nodes instead of relying on estimated costs.
        for (int i = 0; i < width; ++i) {
            if (best_plan.nodes.size() <= g.nodes.size() + 4)
                break;
            Split q = ranked[i];
            if (!sq && q.b == pick.b && q.q == pick.q)
                continue;
            Graph alt = g;
            emit(alt, q, 0);
            if (alt.nodes.size() < best_plan.nodes.size())
                best_plan = move(alt);
        }
        g = move(best_plan);
    }
    Graph build() {
        Graph g(p);
        seed(g);
        vector<I> t = p.goal;
        if (policy.order == 1)
            reverse(t.begin(), t.end());
        if (policy.order == 2)
            shuffle(t.begin(), t.end(), rng);
        if (policy.order == 3) {
            for (int k = 0; k < int(t.size()); k += 6)
                shuffle(t.begin() + k, t.begin() + min(k + 6, int(t.size())), rng);
        }
        Bank B(p.limit);
        size_t processed = 0;
        for (I x : t) {
            for (; processed < g.nodes.size(); ++processed) {
                I v = g.nodes[processed].v;
                if (int(B.live.size()) < policy.max_bank &&
                    (v <= 1000000000LL || B.live.size() < 10))
                    B.insert(v);
            }
            I anchor = 0, mult = 0, residual = x;
            int best = 100;
            for (I t0 : t)
                if (t0 != x && g.has(t0)) {
                    I q = (x + t0 / 2) / t0;
                    if (!q || q > 1000000 || q > p.limit / t0)
                        continue;
                    I r = abs(x - t0 * q);
                    if (r >= x / 512 && r > 0)
                        continue;
                    int score = (q > 1 ? 1 + B.cost(q) : 0) + (r ? 1 + B.cost(r) : 0);
                    if (B.cost(q) == 2)
                        score += bits(q) / 8;
                    if (r && B.cost(r) == 2)
                        score += bits(r) / 8;
                    if (score < best) {
                        best = score;
                        anchor = t0;
                        mult = q;
                        residual = r;
                    }
                }
            if (anchor && best <= max(2, bits(x) / 7)) {
                if (mult > 1) {
                    make(g, B, mult);
                    g.add({anchor * mult, anchor, mult, '*'});
                }
                if (residual) {
                    make(g, B, residual);
                    g.add({x, anchor * mult, residual, x > anchor * mult ? '+' : '-'});
                }
            } else
                make(g, B, x);
        }
        g.trim(p);
        return g;
    }
};

// Allocate on the last read. An empty result for a nontrivial DAG means
// the order could not be emitted within the physical register limit.
static Program lower(const Puzzle &p, const Graph &g, const vector<int> &order) {
    int n = g.nodes.size();
    vector<int> uses(n), reg(n, -1), free;
    for (auto &z : g.nodes)
        if (z.op != 's') {
            ++uses[g.idx(z.a)];
            ++uses[g.idx(z.b)];
        }
    for (int j = 47; j >= 0; --j) {
        if (j < int(p.start.size()) && uses[g.idx(p.start[j])] && reg[g.idx(p.start[j])] < 0)
            reg[g.idx(p.start[j])] = j;
        else
            free.push_back(j);
    }
    Program ans;
    ans.reserve(n);
    for (int i : order) {
        Op z = g.nodes[i];
        if (z.op == 's')
            continue;
        int a = g.idx(z.a), b = g.idx(z.b), ra = reg[a], rb = reg[b];
        if (ra < 0 || rb < 0)
            throw logic_error("non-topological order");
        if (--uses[a] == 0)
            free.push_back(ra);
        if (--uses[b] == 0)
            free.push_back(rb);
        if (free.empty())
            return {};
        reg[i] = free.back();
        free.pop_back();
        ans.push_back({z.op, ra, rb, reg[i]});
        if (!uses[i])
            free.push_back(reg[i]);
    }
    return ans;
}

static Program compile(const Puzzle &p, const Graph &g) {
    vector<int> order(g.nodes.size());
    iota(order.begin(), order.end(), 0);
    auto result = lower(p, g, order);
    if (!result.empty())
        return result;
    // Schedule backwards, choosing sinks with a small live frontier.
    int n = g.nodes.size();
    vector<array<int, 2>> args(n);
    vector<int> uses(n);
    for (int i = 0; i < n; ++i)
        if (g.nodes[i].op != 's') {
            args[i] = {g.idx(g.nodes[i].a), g.idx(g.nodes[i].b)};
            for (int j : args[i])
                ++uses[j];
        }
    for (int attempt = 0; attempt < 5; ++attempt) {
        auto left = uses;
        vector<int> ready;
        vector<char> live(n);
        for (int i = 0; i < n; ++i)
            if (g.nodes[i].op != 's' && !left[i])
                ready.push_back(i);
        order.clear();
        while (!ready.empty()) {
            int best = -10000000, choice = 0;
            for (int k = 0; k < int(ready.size()); ++k) {
                int i = ready[k], a = args[i][0], b = args[i][1];
                int retire = int(live[i]) - !live[a] - (a != b && !live[b]);
                int rank =
                    (attempt == 0 ? i : (attempt == 1 ? -i : int(mix(i + 12345 * attempt) % 512)));
                int value = retire * (attempt == 4 ? 90 : 1024) + rank;
                if (value > best) {
                    best = value;
                    choice = k;
                }
            }
            int i = ready[choice];
            ready[choice] = ready.back();
            ready.pop_back();
            order.push_back(i);
            for (int j : args[i]) {
                live[j] = true;
                if (--left[j] == 0 && g.nodes[j].op != 's')
                    ready.push_back(j);
            }
        }
        reverse(order.begin(), order.end());
        result = lower(p, g, order);
        if (!result.empty())
            return result;
    }
    return {};
}

static Graph reorder(const Puzzle &p, const Graph &g, const vector<I> &preferred) {
    Graph res(p);
    vector<int> mark(g.nodes.size());
    auto visit = [&](auto &&self, I v) -> void {
        int k = g.idx(v);
        if (mark[k] == 2)
            return;
        if (mark[k] == 1)
            throw logic_error("cycle");
        mark[k] = 1;
        Op z = g.nodes[k];
        if (z.op != 's') {
            self(self, z.a);
            self(self, z.b);
            res.add(z);
        }
        mark[k] = 2;
    };
    for (I v : preferred)
        visit(visit, v);
    for (I v : p.goal)
        visit(visit, v);
    res.trim(p);
    return res;
}

// Rebuild a branch while keeping all other definitions. Retained values
// that depend on the chosen root are unavailable until it is rebuilt.
static void improve(Search &s, Graph &g, int sweep) {
    const Puzzle &p = s.p;
    vector<I> pivots;
    unordered_set<I> targets(p.goal.begin(), p.goal.end());
    for (auto &z : g.nodes)
        if (z.op != 's')
            pivots.push_back(z.v);
    shuffle(pivots.begin(), pivots.end(), s.rng);
    if (sweep == 0)
        stable_sort(pivots.begin(), pivots.end(),
                    [&](I a, I b) { return targets.count(a) > targets.count(b); });
    for (I x : pivots) {
        if (!g.has(x))
            continue;
        int n = g.nodes.size(), ix = g.idx(x);
        vector<int> left(n);
        vector<char> drop(n), blocked(n);
        for (I t : p.goal)
            ++left[g.idx(t)];
        for (auto &z : g.nodes)
            if (z.op != 's') {
                ++left[g.idx(z.a)];
                ++left[g.idx(z.b)];
            }
        drop[ix] = 1;
        int saved = 0;
        for (int i = ix; i >= 0; --i)
            if (drop[i]) {
                auto z = g.nodes[i];
                ++saved;
                for (I v : {z.a, z.b}) {
                    int j = g.idx(v);
                    if (!--left[j] && g.nodes[j].op != 's')
                        drop[j] = 1;
                }
            }
        if (saved == 1)
            continue;
        blocked[ix] = 1;
        for (int i = ix + 1; i < n; ++i) {
            auto z = g.nodes[i];
            blocked[i] = blocked[g.idx(z.a)] || blocked[g.idx(z.b)];
        }
        // Keep the most reusable numbers up to the selected dictionary budget.
        vector<I> avail;
        Graph tmp(p);
        for (int i = 0; i < n; ++i)
            if (!drop[i]) {
                auto z = g.nodes[i];

                if (!blocked[i]) {
                    tmp.add(z);
                    if (z.v <= max<I>(1000000, x * 2) || left[i] > 1 || z.op == 's')
                        avail.push_back(z.v);
                }
            }
        int cap = sweep == 0 ? 72 : 86;
        if (int(avail.size()) > cap) {
            stable_sort(avail.begin(), avail.end(), [&](I a, I b) {
                auto priority = [&](I v) {
                    int j = g.idx(v);
                    return 50 * (g.nodes[j].op == 's') + 20 * (v <= 4) + 4 * min(5, left[j]) +
                           3 * (v < 1000000000LL) + 2 * (j < ix);
                };
                return priority(a) > priority(b);
            });
            avail.resize(cap);
        }
        Bank B(p.limit);
        for (I v : avail)
            B.insert(v);
        int base = tmp.nodes.size();
        if (saved <= 3) {
            if (B.cost(x) <= 1)
                B.emit(tmp, x);
            else {
                Op z{};
                if (saved < 3 || !B.two(x, z))
                    continue;
                B.emit(tmp, z.a);
                B.emit(tmp, z.b);
                tmp.add(z);
            }
        } else {
            if (B.cost(1) > 0) {
                I a = p.start[0];
                tmp.add({1, a, a, '/'});
                B.insert(1);
            }
            s.make(tmp, B, x);
        }
        if (int(tmp.nodes.size()) - base >= saved)
            continue;
        for (int i = ix + 1; i < n; ++i)
            if (blocked[i])
                tmp.add(g.nodes[i]);
        // Pull forward only the dependencies used by the replacement.
        vector<I> rank;
        for (int i = 0; i < n; ++i)
            if (!drop[i] || i == ix)
                rank.push_back(g.nodes[i].v);
        auto candidate = reorder(p, tmp, rank);
        if (candidate.nodes.size() < g.nodes.size() && !compile(p, candidate).empty())
            g = move(candidate);
    }
}

static string solve(const string &line) {
    istringstream in(line);
    int pol, n, m, effort;
    uint64_t seed;
    Puzzle p;
    in >> pol >> seed >> effort >> p.limit >> n >> m;
    p.start.resize(n);
    p.goal.resize(m);
    for (auto &x : p.start)
        in >> x;
    for (auto &x : p.goal)
        in >> x;
    Search s(p, pol, seed, effort);
    auto g = s.build();
    s.polishing = true;
    for (int r = 0; r < effort; ++r)
        improve(s, g, r);
    auto ans = compile(p, g);
    if (ans.empty() && g.nodes.size() > p.start.size())
        return "4097";
    ostringstream o;
    o << ans.size();
    for (auto &z : ans)
        o << ' ' << z.op << ' ' << z.a << ' ' << z.b << ' ' << z.d;
    return o.str();
}
#ifndef ELF_LIBRARY
int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    vector<string> jobs;
    string line;
    while (getline(cin, line))
        if (!line.empty())
            jobs.push_back(line);
    vector<string> results(jobs.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < int(jobs.size()); ++i) {
        try {
            results[i] = solve(jobs[i]);
        } catch (const exception &e) {
            results[i] = string("ERROR ") + e.what();
        }
    }
    for (auto &s : results)
        cout << s << '\n';
}
#endif
