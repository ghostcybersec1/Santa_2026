// Combine arithmetic subexpressions from our own searches on the same puzzle.
#define ELF_LIBRARY
#include "elf_search.cpp"

struct Rule {
    int out, a, b;
    char op;
};

struct Archive {
    const Puzzle &p;
    Graph values;
    vector<Rule> rules;
    explicit Archive(const Puzzle &spec) : p(spec), values(spec) {}
    Graph read_graph(istream &in) {
        int l;
        in >> l;
        Graph g(p);
        array<I, 48> reg{};
        copy(p.start.begin(), p.start.end(), reg.begin());
        for (int k = 0; k < l; ++k) {
            char op;
            int i, j, d;
            if (!(in >> op >> i >> j >> d))
                throw logic_error("truncated archive program");
            I a = reg.at(i), b = reg.at(j);
            if (!a || !b || (op == '*' && a > p.limit / b))
                throw logic_error("invalid archive operands");
            I v = op == '+' ? a + b : op == '-' ? a - b : op == '*' ? a * b : a / b;
            reg.at(d) = v;
            g.add({v, a, b, op});
            values.add({v, a, b, op});
        }
        g.trim(p);
        return g;
    }
    // Each recorded value is a potential intermediate. Legal cross-program
    // recipes need not have appeared in either original program.
    void index() {
        int n = values.nodes.size();
        int first = Graph(p).nodes.size();
        auto record = [&](I x, int a, int b, char op) {
            auto it = values.pos.find(x);
            if (it == values.pos.end() || it->second < first || it->second == a || it->second == b)
                return;
            rules.push_back({it->second, a, b, op});
        };
        for (int i = 0; i < n; i++)
            for (int j = 0; j <= i; j++) {
                int a = i, b = j;
                if (values.nodes[a].v < values.nodes[b].v)
                    swap(a, b);
                I x = values.nodes[a].v, y = values.nodes[b].v;
                if (x + y <= p.limit)
                    record(x + y, a, b, '+');
                if (x > y)
                    record(x - y, a, b, '-');
                if (x <= p.limit / y)
                    record(x * y, a, b, '*');
                if (x % y == 0)
                    record(x / y, a, b, '/');
            }
        stable_sort(rules.begin(), rules.end(),
                    [](const Rule &a, const Rule &b) { return a.out < b.out; });
    }
    // Reach a donor value with two operations on values in the incumbent.
    // Store a small number of distinct alternatives to control relaxation cost.
    void bridges(const Graph &g) {
        Bank bank(p.limit);
        for (auto z : g.nodes)
            bank.insert(z.v);
        int size = values.nodes.size();
        for (int target = 0; target < size; ++target) {
            I x = values.nodes[target].v;
            if (g.has(x))
                continue;
            if (bank.cost(x) == 1)
                continue;
            int count = 0;
            auto add = [&](I v, I a, I b, char op) {
                if (v <= 0 || v > p.limit || bank.cost(v) != 1 || count >= 3)
                    return;
                auto w = bank.h[bank.table[bank.slot(v)]];
                if (w.a == x || w.b == x)
                    return;
                if (!values.has(v)) {
                    values.add(w);
                    rules.push_back({values.idx(v), values.idx(w.a), values.idx(w.b), w.op});
                }
                rules.push_back({target, values.idx(a), values.idx(b), op});
                ++count;
            };
            for (auto z : g.nodes) {
                I a = z.v;
                if (a < x)
                    add(x - a, x - a, a, '+');
                if (a > x)
                    add(a - x, a, a - x, '-');
                if (a + x <= p.limit)
                    add(x + a, x + a, a, '-');
                if (a > 1 && x % a == 0)
                    add(x / a, x / a, a, '*');
                if (a % x == 0)
                    add(a / x, a, a / x, '/');
                if (a > 1 && x <= p.limit / a)
                    add(x * a, x * a, a, '/');
                if (count >= 3)
                    break;
            }
        }
    }
    bool pivot(Graph &g, I x) {
        int n = g.nodes.size(), ix = g.idx(x);
        vector<int> refs(n);
        for (I t : p.goal)
            ++refs[g.idx(t)];
        for (auto z : g.nodes)
            if (z.op != 's') {
                ++refs[g.idx(z.a)];
                ++refs[g.idx(z.b)];
            }
        // Private ancestors disappear when this branch is cut. Descendants
        // are unavailable as inputs because that would introduce a cycle.
        vector<char> cut(n), blocked(n);
        cut[ix] = blocked[ix] = true;
        int saved = 0;
        for (int i = ix; i >= 0; --i)
            if (cut[i]) {
                auto z = g.nodes[i];
                ++saved;
                for (I v : {z.a, z.b}) {
                    int j = g.idx(v);
                    if (!--refs[j] && g.nodes[j].op != 's')
                        cut[j] = true;
                }
            }
        if (saved <= 2)
            return false;
        for (int i = ix + 1; i < n; ++i) {
            auto z = g.nodes[i];
            blocked[i] = blocked[g.idx(z.a)] || blocked[g.idx(z.b)];
        }
        int root = values.idx(x);
        vector<int> cost(values.nodes.size(), saved), best(cost.size(), -1);
        for (int i = 0; i < n; ++i)
            if (!cut[i] && !blocked[i])
                cost[values.idx(g.nodes[i].v)] = 0;
        // Relax tree costs. This can overprice reused descendants. The
        // executable graph and the 48-register compiler decide acceptance.
        for (int pass = 0; pass < saved; ++pass) {
            bool changed = false;
            for (int j = 0; j < int(rules.size()); ++j) {
                auto e = rules[j];
                if (cost[e.out] <= 1 || cost[e.a] >= cost[root])
                    continue;
                int v = 1 + cost[e.a] + (e.a == e.b ? 0 : cost[e.b]);
                if (v >= cost[e.out] || v >= cost[root])
                    continue;
                cost[e.out] = v;
                best[e.out] = j;
                changed = true;
            }
            if (!changed || cost[root] <= 2)
                break;
        }
        if (cost[root] >= saved)
            return false;
        Graph tmp(p);
        for (int i = 0; i < n; ++i)
            if (!cut[i] && !blocked[i])
                tmp.add(g.nodes[i]);
        auto emit = [&](auto &&self, int idx) -> void {
            I v = values.nodes[idx].v;
            if (tmp.has(v))
                return;
            auto e = rules.at(best.at(idx));
            self(self, e.a);
            self(self, e.b);
            tmp.add({v, values.nodes[e.a].v, values.nodes[e.b].v, e.op});
        };
        emit(emit, root);
        for (int i = ix + 1; i < n; ++i)
            if (blocked[i])
                tmp.add(g.nodes[i]);
        vector<I> rank;
        for (int i = 0; i < n; ++i)
            if (!cut[i] || i == ix)
                rank.push_back(g.nodes[i].v);
        auto cand = reorder(p, tmp, rank);
        if (cand.nodes.size() >= g.nodes.size() || compile(p, cand).empty())
            return false;
        g = move(cand);
        return true;
    }
    void optimize(Graph &g) {
        index();
        bridges(g);
        for (int pass = 0; pass < 2; pass++) {
            bool changed = false;
            vector<I> roots = p.goal;
            for (auto z : g.nodes)
                if (z.op != 's' && !binary_search(p.goal.begin(), p.goal.end(), z.v))
                    roots.push_back(z.v);
            for (I x : roots)
                if (g.has(x) && g.nodes[g.idx(x)].op != 's')
                    changed |= pivot(g, x);
            if (!changed)
                break;
        }
    }
};

static string merge_line(const string &line) {
    istringstream in(line);
    Puzzle p;
    int n, m, k;
    in >> p.limit >> n >> m >> k;
    p.start.resize(n);
    p.goal.resize(m);
    for (auto &v : p.start)
        in >> v;
    for (auto &v : p.goal)
        in >> v;
    Archive archive(p);
    Graph g = archive.read_graph(in);
    auto base = g.nodes.size();
    for (int i = 1; i < k; i++)
        archive.read_graph(in);
    archive.optimize(g);
    if (g.nodes.size() >= base)
        return "4097";
    auto ans = compile(p, g);
    if (ans.empty())
        return "4097";
    ostringstream out;
    out << ans.size();
    for (auto z : ans)
        out << ' ' << z.op << ' ' << z.a << ' ' << z.b << ' ' << z.d;
    return out.str();
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    vector<string> jobs;
    string line;
    while (getline(cin, line))
        if (!line.empty())
            jobs.push_back(line);
    vector<string> answers(jobs.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < int(jobs.size()); i++) {
        try {
            answers[i] = merge_line(jobs[i]);
        } catch (const exception &e) {
            answers[i] = string("ERROR ") + e.what();
        }
    }
    for (auto &s : answers)
        cout << s << '\n';
}
