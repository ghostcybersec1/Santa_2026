// Reinterpret an existing program and remove helpers by symbolic reachability.
#define ELF_LIBRARY
#include "elf_search.cpp"

struct Recipe {
    int a, b;
    char op;
};

// A helper is dispensable when every target can still be built without it.
// We take the first reachable derivation for each value and never introduce
// cycles. The existing register schedule is only a hint for tie-breaking.
static bool prune_once(const Puzzle &p, Graph &g) {
    const int n = g.nodes.size();
    vector<vector<Recipe>> ways(n);
    vector<char> forced(n);
    for (I t : p.goal)
        forced[g.idx(t)] = true;
    for (int i = 0; i < n; ++i) {
        auto z = g.nodes[i];
        if (z.op == 's')
            forced[i] = true;
        else
            ways[i].push_back({g.idx(z.a), g.idx(z.b), z.op});
    }
    auto add = [&](I x, int a, int b, char op) {
        auto it = g.pos.find(x);
        if (it == g.pos.end() || it->second == a || it->second == b)
            return;
        int j = it->second;
        if (g.nodes[j].op != 's')
            ways[j].push_back({a, b, op});
    };
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j) {
            int a = i, b = j;
            if (g.nodes[a].v < g.nodes[b].v)
                swap(a, b);
            I v = g.nodes[a].v, w = g.nodes[b].v;
            if (v + w <= p.limit)
                add(v + w, a, b, '+');
            if (v > w)
                add(v - w, a, b, '-');
            if (v <= p.limit / w)
                add(v * w, a, b, '*');
            if (v % w == 0)
                add(v / w, a, b, '/');
        }
    // Forbid one non-goal. At most n waves, usually only two.
    vector<char> seen(n);
    vector<Op> chosen;
    chosen.reserve(n);
    for (int banned = n - 1; banned >= 0; --banned)
        if (!forced[banned]) {
            fill(seen.begin(), seen.end(), 0);
            chosen.clear();
            bool changed = true;
            while (changed) {
                changed = false;
                for (int i = 0; i < n; ++i)
                    if (i != banned && !seen[i]) {
                        Op z = g.nodes[i];
                        if (z.op == 's') {
                            seen[i] = true;
                            changed = true;
                            continue;
                        }
                        for (auto e : ways[i])
                            if (seen[e.a] && seen[e.b]) {
                                chosen.push_back({z.v, g.nodes[e.a].v, g.nodes[e.b].v, e.op});
                                seen[i] = true;
                                changed = true;
                                break;
                            }
                    }
            }
            bool ok = true;
            for (I t : p.goal)
                if (!seen[g.idx(t)]) {
                    ok = false;
                    break;
                }
            if (!ok)
                continue;
            Graph candidate(p);
            for (auto z : chosen)
                candidate.add(z);
            candidate.trim(p);
            if (!compile(p, candidate).empty()) {
                g = move(candidate);
                return true;
            }
        }
    return false;
}

// Try a single new integer that can replace private branches in two or more
// outputs. Enumerate inverse demands, join them on the integer and keep
// only substitutions whose prerequisites are already available.
static bool share_once(const Puzzle &p, Graph &g) {
    const int n = g.nodes.size();
    vector<int> count(n);
    for (I t : p.goal)
        ++count[g.idx(t)];
    for (auto z : g.nodes)
        if (z.op != 's') {
            ++count[g.idx(z.a)];
            ++count[g.idx(z.b)];
        }
    Bank B(p.limit);
    for (auto z : g.nodes)
        B.insert(z.v);
    struct Demand {
        int i;
        Op z;
    };
    unordered_map<I, vector<Demand>> options;
    for (int i = 0; i < n; ++i) {
        Op z = g.nodes[i];
        if (z.op == 's')
            continue;
        auto expendable = [&](I v) {
            int j = g.idx(v);
            return count[j] == 1 && g.nodes[j].op != 's';
        };
        if (!expendable(z.a) && !expendable(z.b))
            continue;
        auto offer = [&](I h, I a, I b, char op) {
            if (h <= 0 || h > p.limit || B.cost(h) != 1)
                return;
            auto w = B.h[B.table[B.slot(h)]];
            if (g.idx(w.a) >= i || g.idx(w.b) >= i)
                return;
            auto &opts = options[h];
            if (opts.empty() || opts.back().i != i)
                opts.push_back({i, {z.v, a, b, op}});
        };
        for (int j = 0; j < i; ++j) {
            I a = g.nodes[j].v, x = z.v;
            if (x > a)
                offer(x - a, x - a, a, '+');
            if (a > x)
                offer(a - x, a, a - x, '-');
            if (x + a <= p.limit)
                offer(x + a, x + a, a, '-');
            if (x % a == 0)
                offer(x / a, x / a, a, '*');
            if (a % x == 0)
                offer(a / x, a, a / x, '/');
            if (x <= p.limit / a)
                offer(x * a, x * a, a, '/');
        }
    }
    vector<pair<int, I>> keys;
    for (auto &kv : options)
        if (kv.second.size() >= 2)
            keys.emplace_back(-int(kv.second.size()), kv.first);
    sort(keys.begin(), keys.end());
    int tries = 0;
    for (auto [negsize, h] : keys) {
        if (++tries > 100)
            break;
        auto &opts = options[h];
        Graph candidate(p);
        size_t k = 0;
        for (int i = 0; i < n; ++i) {
            if (k < opts.size() && opts[k].i == i) {
                if (!k)
                    candidate.add(B.h[B.table[B.slot(h)]]);
                candidate.add(opts[k++].z);
            } else
                candidate.add(g.nodes[i]);
        }
        candidate.trim(p);
        if (candidate.nodes.size() < g.nodes.size() && !compile(p, candidate).empty()) {
            g = move(candidate);
            return true;
        }
    }
    return false;
}

static string polish(string line) {
    istringstream in(line);
    Puzzle p;
    int n, m, l, rounds;
    uint64_t seed;
    in >> seed >> rounds >> p.limit >> n >> m >> l;
    p.start.resize(n);
    p.goal.resize(m);
    for (auto &v : p.start)
        in >> v;
    for (auto &v : p.goal)
        in >> v;
    Graph g(p);
    vector<I> r(48);
    copy(p.start.begin(), p.start.end(), r.begin());
    for (int k = 0; k < l; ++k) {
        char op;
        int i, j, d;
        if (!(in >> op >> i >> j >> d))
            throw logic_error("truncated input");
        I a = r.at(i), b = r.at(j);
        if (!a || !b || (op == '*' && a > p.limit / b))
            throw logic_error("invalid input");
        I v = op == '+' ? a + b : op == '-' ? a - b : op == '*' ? a * b : a / b;
        g.add({v, a, b, op});
        r.at(d) = v;
    }
    g.trim(p);
    for (int it = 0; it < rounds; ++it) {
        while (prune_once(p, g)) {
        }
        for (int j = 0; j < 6 && share_once(p, g); ++j) {
        }
        if (it + 1 < rounds) {
            Search s(p, 10, seed + it, 1);
            s.polishing = true;
            improve(s, g, 0);
        }
    }
    auto ans = compile(p, g);
    if (ans.empty() || int(ans.size()) >= l)
        return "4097";
    ostringstream o;
    o << ans.size();
    for (auto z : ans)
        o << ' ' << z.op << ' ' << z.a << ' ' << z.b << ' ' << z.d;
    return o.str();
}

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
            results[i] = polish(jobs[i]);
        } catch (const exception &e) {
            results[i] = string("ERROR ") + e.what();
        }
    }
    for (auto &v : results)
        cout << v << '\n';
}
