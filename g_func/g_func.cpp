#include <iostream>
#include <sstream>
#include <vector>
#include <string>
#include <algorithm>
#include <random>
#include <numeric>
#include <chrono>
#include <unordered_map>
#include <functional>
#include <iomanip>
#include <cstdint>
#include <map>
#include <set>
#include <ctime>
#include <cstdlib>

using namespace std;
using Clock = chrono::high_resolution_clock;

// ============================================================
// BoolMatrix
// ============================================================
class BoolMatrix {
private:
    vector<vector<unsigned char>> rows;
    size_t n;
    size_t bytesPerRow;
public:
    BoolMatrix() : n(0), bytesPerRow(0) {}
    BoolMatrix(size_t m, size_t n_bits) {
        n = n_bits;
        bytesPerRow = (n + 7) >> 3;
        rows.assign(m, vector<unsigned char>(bytesPerRow, 0));
    }
    void setRowRaw(size_t idx, const vector<unsigned char>& raw) {
        if (idx < rows.size()) rows[idx] = raw;
    }
    vector<unsigned char> getRow(size_t idx) const { return rows[idx]; }
    bool getBit(const vector<unsigned char>& row, size_t pos) const {
        return ((row[pos >> 3] >> (7 - (pos & 7))) & 1) != 0;
    }
    void setBit(vector<unsigned char>& row, size_t pos, bool val) const {
        if (val) row[pos >> 3] |= (1 << (7 - (pos & 7)));
        else     row[pos >> 3] &= ~(1 << (7 - (pos & 7)));
    }
    static size_t weight(const vector<unsigned char>& row) {
        static const unsigned char bc[256] = {
            0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,
            1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
            1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
            2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
            1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
            2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
            2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
            3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,4,5,5,6,5,6,6,7,5,6,6,7,6,7,7,8
        };
        size_t t = 0;
        for (unsigned char b : row) t += bc[b];
        return t;
    }
    static BoolMatrix buildDMatrix_T(const BoolMatrix& A, const BoolMatrix& B) {
        size_t m = A.getRowCount(), n = A.getColumnCount();
        size_t bpr = (n + 7) >> 3;
        BoolMatrix D(n, n);
        for (size_t j = 0; j < n; ++j) {
            vector<unsigned char> drow(bpr, 0xFF);
            for (size_t i = 0; i < m; ++i) {
                const auto& ar = A.getRow(i);
                bool bij = B.getBit(B.getRow(i), j);
                if (bij) for (size_t b = 0; b < bpr; ++b) drow[b] &= ar[b];
                else     for (size_t b = 0; b < bpr; ++b) drow[b] &= (unsigned char)(~ar[b]);
            }
            D.setRowRaw(j, drow);
        }
        return D;
    }
    void printMatrix() const {
        for (const auto& row : rows) {
            for (size_t j = 0; j < n; ++j) cout << (getBit(row, j) ? '1' : '0');
            cout << '\n';
        }
    }
    size_t getRowCount()    const { return rows.size(); }
    size_t getColumnCount() const { return n; }
};

// ============================================================
// gFunc тип
// ============================================================
using gFunc = function<vector<unsigned char>(const vector<unsigned char>&)>;

static uint32_t rowToIdx(const vector<unsigned char>& row, size_t n) {
    uint32_t idx = 0; size_t bits = 0;
    for (size_t b = 0; b < (n + 7) / 8 && bits < n; ++b)
        for (int p = 7; p >= 0 && bits < n; --p, ++bits)
            idx = (idx << 1) | ((row[b] >> p) & 1u);
    return idx;
}
static vector<unsigned char> idxToRow(uint32_t idx, size_t n) {
    vector<unsigned char> out((n + 7) / 8, 0);
    for (size_t pos = 0; pos < n; ++pos)
        if ((idx >> (n - 1 - pos)) & 1u) out[pos >> 3] |= (1 << (7 - (pos & 7)));
    return out;
}

struct Bijection { gFunc g, g_inv; };

// случайная биекция
Bijection make_random_g(size_t n, mt19937& rng) {
    size_t N = 1u << n;
    vector<uint32_t> perm(N); iota(perm.begin(), perm.end(), 0);
    for (uint32_t i = N - 1; i > 0; --i) {
        uniform_int_distribution<uint32_t> d(0, i);
        swap(perm[i], perm[d(rng)]);
    }
    vector<uint32_t> inv(N);
    for (uint32_t i = 0; i < N; ++i) inv[perm[i]] = i;
    return {
        [perm,n](const vector<unsigned char>& r) { return idxToRow(perm[rowToIdx(r,n)],n); },
        [inv, n](const vector<unsigned char>& r) { return idxToRow(inv[rowToIdx(r,n)],n); }
    };
}

// тождественная
Bijection make_identity_g(size_t n) {
    return {
        [](const vector<unsigned char>& r) { return r; },
        [](const vector<unsigned char>& r) { return r; }
    };
}

// циклический сдвиг влево на 1 бит
Bijection make_cyclic_shift_g(size_t n) {
    // g(x): сдвиг влево на 1; g_inv(x): сдвиг вправо на 1
    gFunc g = [n](const vector<unsigned char>& r) {
        uint32_t v = rowToIdx(r, n);
        uint32_t mask = (1u << n) - 1;
        uint32_t shifted = ((v << 1) | (v >> (n - 1))) & mask;
        return idxToRow(shifted, n);
        };
    gFunc g_inv = [n](const vector<unsigned char>& r) {
        uint32_t v = rowToIdx(r, n);
        uint32_t mask = (1u << n) - 1;
        uint32_t shifted = ((v >> 1) | ((v & 1u) << (n - 1))) & mask;
        return idxToRow(shifted, n);
        };
    return { g, g_inv };
}

// ============================================================
// класс функций Медведева
// ============================================================

static string shiftStr(const string& s, int k) {
    int len = (int)s.size();
    if (!len) return s;
    k = ((k % len) + len) % len;
    return s.substr(k) + s.substr(0, k);
}

static string minCyclicShift(const string& s, int& pos) {
    string ss = s + s;
    int n = (int)ss.size();
    int i = 0; pos = 0;
    while (i < n / 2) {
        pos = i;
        int j = i + 1, k = i;
        while (j < n && ss[k] <= ss[j]) {
            if (ss[k] < ss[j]) k = i; else ++k; ++j;
        }
        while (i <= k) i += j - k;
    }
    return ss.substr(pos, n / 2);
}

static vector<string> lyndonWords(int n) {
    vector<string> res;
    string w = "0"; res.push_back("0");
    while (w != "1") {
        int lw = (int)w.size();
        int pref = n % lw;
        int rep = n / lw;
        string z;
        for (int i = 0; i < rep; ++i) z += w;
        z += w.substr(0, pref);
        if (z.back() == '0') z.back() = '1';
        else {
            int j = (int)z.size() - 1;
            while (j > 0 && z[j] == '1') --j;
            z = z.substr(0, j) + '1';
        }
        res.push_back(z);
        w = z;
    }
    return res;
}

// строит случайную g из класса Медведева для заданного n
// возвращает Bijection (g и g_inv вычисляются через полную таблицу)
Bijection make_medvedev_g(size_t n, unsigned seed) {
    srand(seed);
    vector<string> Lyndon = lyndonWords((int)n);

    // vec_expansion
    map<string, int> table;
    for (auto& val : Lyndon) {
        int lv = (int)val.size();
        if ((int)n % lv != 0) continue;
        int rep = (int)n / lv;
        string expanded = val;
        for (int j = 1; j < rep; ++j) expanded += val;
        table[expanded] = lv;
    }

    // group by class size
    map<int, vector<string>> bijection;
    for (auto& p : table) bijection[p.second].push_back(p.first);

    // shuffle within each group (h)
    for (auto& p : bijection) {
        auto& v = p.second;
        for (int i = (int)v.size() - 1; i > 0; --i) {
            int j = rand() % (i + 1);
            swap(v[i], v[j]);
        }
    }

    // generate q (cyclic shifts)
    map<int, vector<string>> table_q;
    for (auto& p : bijection) {
        vector<string> shifted;
        for (auto& s : p.second) {
            int k = rand() % (int)n;
            shifted.push_back(shiftStr(s, k));
        }
        table_q[p.first] = shifted;
    }

    // table a->q(a)
    map<string, string> table_a_q;
    for (auto& e1 : bijection) {
        int key = e1.first;
        auto& v1 = e1.second;
        auto& v2 = table_q[key];
        for (size_t i = 0; i < v1.size(); ++i)
            if (i < v2.size()) table_a_q[v1[i]] = v2[i];
    }

    // power classes (order matches bijection iteration)
    vector<int> power_class;
    for (auto& p : table) power_class.push_back(p.second);

    // build full Func map
    map<string, string> Func;
    int idx = 0;
    for (auto& p : table_a_q) {
        int cp = power_class.at(idx);
        for (int j = 0; j < cp; ++j) {
            Func[shiftStr(p.first, j)] = shiftStr(p.second, j);
        }
        ++idx;
    }

    // build lookup tables perm and perm_inv as uint32
    size_t N = 1u << n;
    vector<uint32_t> perm(N, 0), inv(N, 0);

    for (auto& p : Func) {
        // key string -> index
        uint32_t from = 0, to = 0;
        for (size_t i = 0; i < p.first.size() && i < n; ++i)
            from = (from << 1) | (p.first[i] == '1' ? 1 : 0);
        for (size_t i = 0; i < p.second.size() && i < n; ++i)
            to = (to << 1) | (p.second[i] == '1' ? 1 : 0);
        perm[from] = to;
    }
    for (uint32_t i = 0; i < N; ++i) inv[perm[i]] = i;

    return {
        [perm,n](const vector<unsigned char>& r) { return idxToRow(perm[rowToIdx(r,n)],n); },
        [inv, n](const vector<unsigned char>& r) { return idxToRow(inv[rowToIdx(r,n)],n); }
    };
}

// ============================================================
// isSubstitutionMatrix
// ============================================================
bool isSubstitutionMatrix(const BoolMatrix& D) {
    size_t n = D.getColumnCount();
    unordered_map<string, vector<size_t>> rowGroups;
    for (size_t i = 0; i < n; ++i) {
        auto row = D.getRow(i);
        string key; key.reserve(n);
        for (size_t j = 0; j < n; ++j) key += (D.getBit(row, j) ? '1' : '0');
        rowGroups[key].push_back(i);
    }
    for (const auto& group : rowGroups) {
        size_t classSize = group.second.size();
        size_t rowWeight = 0;
        auto sampleRow = D.getRow(group.second[0]);
        for (size_t j = 0; j < n; ++j) if (D.getBit(sampleRow, j)) rowWeight++;
        if (classSize != rowWeight) return false;
    }
    return true;
}

// ============================================================
// результат атаки
// ============================================================
struct AttackResult {
    size_t numKeys;
    bool   trueFound;
    double timeMs;
    // для детального анализа n=3, m=8
    vector<tuple<vector<int>, vector<size_t>,
        vector<unsigned char>, vector<unsigned char>>> solutions;
};

// ============================================================
// АТАКА
// ============================================================
AttackResult run_attack(
    const BoolMatrix& P, const BoolMatrix& C,
    const gFunc& g_inv,
    const vector<int>& truePi1, const vector<size_t>& truePi2,
    const vector<unsigned char>& trueB, const vector<unsigned char>& trueD,
    bool collectSolutions = false)
{
    size_t n = P.getColumnCount(), m = P.getRowCount();
    size_t bytes = (n + 7) >> 3;
    auto t0 = Clock::now();

    using Key4 = tuple<vector<int>, vector<size_t>,
        vector<unsigned char>, vector<unsigned char>>;
    set<Key4> sol_set;
    bool trueFound = false;

    auto Pm = P.getRow(m - 1);
    vector<vector<unsigned char>> Pxor(m - 1);
    vector<size_t> weights(m - 1);
    for (size_t i = 0;i < m - 1;++i) {
        auto Pi = P.getRow(i);
        vector<unsigned char> row(bytes);
        for (size_t b = 0;b < bytes;++b) row[b] = Pi[b] ^ Pm[b];
        Pxor[i] = row; weights[i] = BoolMatrix::weight(row);
    }
    BoolMatrix PxorMat(m - 1, n);
    for (size_t i = 0;i < m - 1;++i) PxorMat.setRowRaw(i, Pxor[i]);

    vector<size_t> pi2(n); iota(pi2.begin(), pi2.end(), 0);
    do {
        for (uint64_t mask = 0; mask < (1ULL << n); ++mask) {
            vector<unsigned char> d(bytes, 0);
            for (size_t j = 0;j < n;++j)
                if (mask & (1ULL << j)) d[j >> 3] |= (1 << (7 - (j & 7)));

            vector<vector<unsigned char>> Q(m);
            bool fail = false;
            for (size_t i = 0;i < m;++i) {
                auto Ci = C.getRow(i);
                vector<unsigned char> after(bytes, 0);
                for (size_t j = 0;j < n;++j) {
                    bool v = (Ci[j >> 3] >> (7 - (j & 7))) & 1;
                    if (v) after[pi2[j] >> 3] |= (1 << (7 - (pi2[j] & 7)));
                }
                for (size_t b = 0;b < bytes;++b) after[b] ^= d[b];
                Q[i] = g_inv(after);
            }

            BoolMatrix Qxor(m - 1, n);
            for (size_t i = 0;i < m - 1;++i) {
                vector<unsigned char> qx(bytes);
                for (size_t b = 0;b < bytes;++b) qx[b] = Q[i][b] ^ Q[m - 1][b];
                if (BoolMatrix::weight(qx) != weights[i]) { fail = true;break; }
                Qxor.setRowRaw(i, qx);
            }
            if (fail) continue;

            BoolMatrix D = BoolMatrix::buildDMatrix_T(PxorMat, Qxor);
            if (!isSubstitutionMatrix(D)) continue;

            vector<int> cur(n, -1); vector<bool> used(n, false);
            function<void(int)> dfs = [&](int row) {
                if (row == (int)n) {
                    vector<unsigned char> pi1invQm(bytes, 0);
                    for (size_t j = 0;j < n;++j) {
                        bool v = (Q[m - 1][j >> 3] >> (7 - (j & 7))) & 1;
                        if (v) pi1invQm[cur[j] >> 3] |= (1 << (7 - (cur[j] & 7)));
                    }
                    vector<unsigned char> bvec(bytes);
                    for (size_t k = 0;k < bytes;++k) bvec[k] = pi1invQm[k] ^ Pm[k];
                    sol_set.insert({ cur,pi2,bvec,d });
                    if (cur == truePi1 && pi2 == truePi2 && bvec == trueB && d == trueD)
                        trueFound = true;
                    return;
                }
                auto r = D.getRow(row);
                for (size_t col = 0;col < n;++col) {
                    if (D.getBit(r, col) && !used[col]) {
                        cur[row] = (int)col; used[col] = true;
                        dfs(row + 1); used[col] = false;
                    }
                }
                };
            dfs(0);
        }
    } while (next_permutation(pi2.begin(), pi2.end()));

    double ms = chrono::duration<double, milli>(Clock::now() - t0).count();

    AttackResult res;
    res.numKeys = sol_set.size();
    res.trueFound = trueFound;
    res.timeMs = ms;
    if (collectSolutions)
        for (auto& s : sol_set) res.solutions.push_back(s);
    return res;
}

// ============================================================
// шифрование матрицы P
// ============================================================
BoolMatrix encrypt_matrix(const BoolMatrix& P,
    const vector<int>& pi1, const vector<size_t>& pi2,
    const vector<unsigned char>& b, const vector<unsigned char>& d,
    const gFunc& g, size_t n)
{
    size_t m = P.getRowCount(), bytes = (n + 7) >> 3;
    BoolMatrix C(m, n);
    for (size_t i = 0;i < m;++i) {
        auto row = P.getRow(i);
        for (size_t k = 0;k < bytes;++k) row[k] ^= b[k];
        vector<unsigned char> a1(bytes, 0);
        for (size_t j = 0;j < n;++j) {
            bool v = (row[pi1[j] >> 3] >> (7 - (pi1[j] & 7))) & 1;
            if (v) a1[j >> 3] |= (1 << (7 - (j & 7)));
        }
        auto ag = g(a1);
        for (size_t k = 0;k < bytes;++k) ag[k] ^= d[k];
        vector<unsigned char> a2(bytes, 0);
        for (size_t j = 0;j < n;++j) {
            bool v = (ag[pi2[j] >> 3] >> (7 - (pi2[j] & 7))) & 1;
            if (v) a2[j >> 3] |= (1 << (7 - (j & 7)));
        }
        C.setRowRaw(i, a2);
    }
    return C;
}

// матрица всех 2^n векторов
BoolMatrix make_all_P(size_t n) {
    size_t N = 1u << n, bytes = (n + 7) >> 3;
    BoolMatrix P(N, n);
    for (size_t i = 0;i < N;++i) {
        vector<unsigned char> row(bytes, 0);
        for (size_t j = 0;j < n;++j)
            if ((i >> (n - 1 - j)) & 1) row[j >> 3] |= (1 << (7 - (j & 7)));
        P.setRowRaw(i, row);
    }
    return P;
}

// случайный ключ
struct Key {
    vector<int> pi1; vector<size_t> pi2;
    vector<unsigned char> b, d;
};
Key make_random_key(size_t n, mt19937& rng) {
    uniform_int_distribution<int> bit(0, 1);
    size_t bytes = (n + 7) >> 3;
    Key k;
    k.pi1.resize(n); iota(k.pi1.begin(), k.pi1.end(), 0); shuffle(k.pi1.begin(), k.pi1.end(), rng);
    k.pi2.resize(n); iota(k.pi2.begin(), k.pi2.end(), 0); shuffle(k.pi2.begin(), k.pi2.end(), rng);
    k.b.assign(bytes, 0); k.d.assign(bytes, 0);
    for (size_t j = 0;j < n;++j) {
        if (bit(rng)) k.b[j >> 3] |= (1 << (7 - (j & 7)));
        if (bit(rng)) k.d[j >> 3] |= (1 << (7 - (j & 7)));
    }
    return k;
}

// вектор -> строка битов
string vecToBitStr(const vector<unsigned char>& v, size_t n) {
    string s; for (size_t i = 0;i < n;++i) s += (((v[i >> 3] >> (7 - (i & 7))) & 1) ? '1' : '0');
    return s;
}

// печать таблицы истинности биекции g: x -> g(x)
void printGTable(const Bijection& bij, size_t n, const string& indent = "      ") {
    size_t N = 1u << n;
    cout << indent << "g table (" << N << " rows):\n";
    cout << indent << "  x    ->   g(x)\n";
    cout << indent << "  ---------------\n";
    for (uint32_t x = 0; x < N; ++x) {
        auto in = idxToRow(x, n);
        auto out = bij.g(in);
        cout << indent << "  " << vecToBitStr(in, n)
            << "  ->  " << vecToBitStr(out, n) << "\n";
    }
}

// ============================================================
// Таблица результатов
// ============================================================
void printTableHeader() {
    cout << string(72, '-') << "\n";
    cout << setw(5) << "n" << setw(5) << "m"
        << setw(18) << "avg keys"
        << setw(14) << "P(unique)"
        << setw(16) << "avg time(ms)" << "\n";
    cout << string(72, '-') << "\n";
}
void printTableRow(size_t n, size_t m, double avgK, double pU, double avgT) {
    cout << setw(5) << n << setw(5) << m
        << setw(18) << fixed << setprecision(2) << avgK
        << setw(14) << fixed << setprecision(3) << pU
        << setw(16) << fixed << setprecision(2) << avgT << "\n";
}



// ============================================================
// сводная таблица для разных классов g
// ============================================================
void experiment_by_g_class(size_t n, size_t m, int runs,
    bool allPlaintexts, mt19937& rng)
{
    BoolMatrix P_all = make_all_P(n);

    struct GClass {
        string name;
        function<Bijection(mt19937&, int)> make;
    };

    // объявляем классы
    vector<GClass> classes;
    classes.push_back({ "Random",   [n](mt19937& r,int) { return make_random_g(n,r); } });
    classes.push_back({ "Identity", [n](mt19937& r,int) { return make_identity_g(n); } });
    classes.push_back({ "CyclicShift",[n](mt19937& r,int) { return make_cyclic_shift_g(n); } });
    classes.push_back({ "Medvedev", [n](mt19937& r,int seed) { return make_medvedev_g(n,(unsigned)seed); } });

    string mode = allPlaintexts ? "all 2^n plaintexts" : "random plaintexts";
    cout << "\n=== Comparison by g class: n=" << n << " m=" << m
        << " runs=" << runs << " [" << mode << "] ===\n";
    cout << string(72, '-') << "\n";
    cout << setw(14) << "g class"
        << setw(14) << "avg keys"
        << setw(14) << "P(unique)"
        << setw(14) << "unique cnt"
        << setw(16) << "avg time(ms)" << "\n";
    cout << string(72, '-') << "\n";

    uniform_int_distribution<int> bitd(0, 1);

    for (auto& gc : classes) {
        double sumK = 0, sumT = 0; int uniq = 0, tf = 0;
        for (int r = 0;r < runs;++r) {
            auto bij = gc.make(rng, r * 1000 + 42);
            auto k = make_random_key(n, rng);
            BoolMatrix P_use = allPlaintexts ? P_all : [&]() {
                BoolMatrix Pr(m, n); size_t bytes = (n + 7) >> 3;
                for (size_t i = 0;i < m;++i) {
                    vector<unsigned char> row(bytes, 0);
                    for (size_t j = 0;j < n;++j) if (bitd(rng)) row[j >> 3] |= (1 << (7 - (j & 7)));
                    Pr.setRowRaw(i, row);
                }
                return Pr;
                }();
            BoolMatrix C = encrypt_matrix(P_use, k.pi1, k.pi2, k.b, k.d, bij.g, n);
            auto res = run_attack(P_use, C, bij.g_inv, k.pi1, k.pi2, k.b, k.d, false);
            sumK += res.numKeys; sumT += res.timeMs;
            if (res.numKeys == 1) uniq++;
            if (res.trueFound) tf++;
        }
        double avgK = sumK / runs, pU = (double)uniq / runs, avgT = sumT / runs;
        cout << setw(14) << gc.name
            << setw(14) << fixed << setprecision(2) << avgK
            << setw(14) << fixed << setprecision(3) << pU
            << setw(14) << uniq
            << setw(16) << fixed << setprecision(2) << avgT << "\n";
    }
    cout << string(72, '-') << "\n";
}

// ============================================================
// MAIN
// ============================================================
int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    mt19937 rng(42);

    cout << "==============================================\n";
    cout << "  ACBF ATTACK -- experiments\n";
    cout << "==============================================\n\n";
    cout << "Select mode:\n";
    cout << "  1 -- Single run (show all solutions)\n";
    cout << "  2 -- Comparison table: different g classes\n";
    cout << "  3 -- All of the above\n";
    cout << "Mode: ";
    int mode; cin >> mode;

    // --------------------------------------------------------
    // РЕЖИМ 1: одиночный запуск
    // --------------------------------------------------------
    if (mode == 1 || mode == 3) {
        cout << "\n--- Mode 1: single run ---\n";
        int m = 0, n = 0;
        cout << "m: "; cin >> m;
        cout << "n: "; cin >> n;
        size_t bytes = (n + 7) >> 3;
        BoolMatrix P(m, n);
        uniform_int_distribution<int> bitd(0, 1);
        for (size_t i = 0;i < (size_t)m;++i) {
            vector<unsigned char> row(bytes, 0);
            for (size_t j = 0;j < (size_t)n;++j) if (bitd(rng)) row[j >> 3] |= (1 << (7 - (j & 7)));
            P.setRowRaw(i, row);
        }
        cout << "\nMatrix P:\n"; P.printMatrix();

        cout << "\nSelect g:\n"
            << "  1 -- random\n  2 -- identity\n"
            << "  3 -- cyclic shift\n  4 -- Medvedev class\n";
        cout << "g: "; int gc; cin >> gc;
        Bijection bij;
        string gname;
        if (gc == 1) { bij = make_random_g(n, rng); gname = "random"; }
        else if (gc == 2) { bij = make_identity_g(n); gname = "identity"; }
        else if (gc == 3) { bij = make_cyclic_shift_g(n); gname = "cyclic shift"; }
        else { bij = make_medvedev_g(n, 12345); gname = "Medvedev"; }

        auto k = make_random_key(n, rng);
        BoolMatrix C = encrypt_matrix(P, k.pi1, k.pi2, k.b, k.d, bij.g, n);

        cout << "\nTrue parameters (g=" << gname << "):\n";
        cout << "pi1:"; for (auto v : k.pi1) cout << " " << v + 1; cout << "\n";
        cout << "pi2:"; for (auto v : k.pi2) cout << " " << v + 1; cout << "\n";
        cout << "b: " << vecToBitStr(k.b, n) << "\n";
        cout << "d: " << vecToBitStr(k.d, n) << "\n";
        cout << "\nMatrix C:\n"; C.printMatrix();
        cout << "\nRunning attack...\n";

        auto res = run_attack(P, C, bij.g_inv, k.pi1, k.pi2, k.b, k.d, true);
        cout << "\nFOUND SOLUTIONS (" << res.numKeys << "):\n";
        for (auto& [p1, p2, bv, dv] : res.solutions) {
            cout << "  pi1:";for (auto v : p1)cout << " " << v + 1; cout << "\n";
            cout << "  pi2:";for (auto v : p2)cout << " " << v + 1; cout << "\n";
            cout << "  b: " << vecToBitStr(bv, n) << "\n";
            cout << "  d: " << vecToBitStr(dv, n) << "\n\n";
        }
        cout << (res.trueFound ? "true key found\n" : "true key NOT found\n");
        cout << "Time: " << fixed << setprecision(1) << res.timeMs << " ms\n";
    }

   
    // --------------------------------------------------------
    // РЕЖИМ 2: сравнение классов g
    // --------------------------------------------------------
    if (mode == 2 || mode == 3) {
        cout << "\n--- Mode 3: comparison by g class ---\n";
        int runs = 0;
        int n = 0;
        int m = 0;
        bool flag = 0;
        cout << "Runs per configuration: "; cin >> runs;
        cout << "n: "; cin >> n;
        cout << "m: "; cin >> m;
        cout << "print 0 for random texts or 1 for all: "; cin >> flag;
        //случайные
        experiment_by_g_class(n, m, runs, flag, rng);
        
    }

    cout << "\nDone.\n";
    return 0;
}
