#include <iostream>
#include <sstream>
#include <vector>
#include <string>
#include <algorithm>
#include <random>
#include <numeric>
#include <chrono>
#include <unordered_set>
#include <unordered_map>
#include <functional>
#include <iomanip>
#include <cstdint>
#include <stdexcept>
#include <map>
#include <set>

using namespace std;
using Clock = chrono::high_resolution_clock;

class BoolMatrix {
private:
    vector<vector<unsigned char>> rows;
    size_t n;
    size_t bytesPerRow;

public:
    BoolMatrix() : n(0), bytesPerRow(0) {}

    BoolMatrix(size_t m, size_t n_bits) {
        n = n_bits;
        bytesPerRow = (n + 7) >> 3;  // (n+7)/8 -> (n+7)>>3
        rows.assign(m, vector<unsigned char>(bytesPerRow, 0));
    }

    void setRowFromBits(size_t idx, const vector<unsigned char>& raw) {
        if (idx < rows.size()) rows[idx] = raw;
    }

    void setRowFromString(size_t idx, const string& s) {
        if (idx >= rows.size()) return;
        vector<unsigned char> r(bytesPerRow, 0);
        size_t bitIndex = 0;
        for (char c : s) {
            if (c != '0' && c != '1') continue;
            if (bitIndex >= n) break;
            if (c == '1') r[bitIndex >> 3] |= (1 << (7 - (bitIndex & 7)));
            ++bitIndex;
        }
        rows[idx] = r;
    }

    void setRowRaw(size_t idx, const vector<unsigned char>& raw) {
        if (idx < rows.size()) rows[idx] = raw;
    }

    vector<unsigned char> getRow(size_t idx) const {
        return rows[idx];
    }

    bool getBit(const vector<unsigned char>& row, size_t pos) const {
        return ((row[pos >> 3] >> (7 - (pos & 7))) & 1) != 0;
    }

    void setBit(vector<unsigned char>& row, size_t pos, bool val) const {
        if (val) row[pos >> 3] |= (1 << (7 - (pos & 7)));
        else     row[pos >> 3] &= ~(1 << (7 - (pos & 7)));
    }

    static size_t weight(const vector<unsigned char>& row) {
        static const unsigned char bitCount[256] = {
            0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,
            1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,
            1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,
            2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
            1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,
            2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
            2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
            3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
            1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,
            2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
            2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
            3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
            2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
            3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
            3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
            4,5,5,6,5,6,6,7,5,6,6,7,6,7,7,8
        };
        size_t total = 0;
        for (unsigned char byte : row)
            total += bitCount[byte];
        return total;
    }

    BoolMatrix permuteColumns(const vector<int>& perm) const {
        BoolMatrix res(rows.size(), n);
        for (size_t r = 0; r < rows.size(); ++r) {
            vector<unsigned char> newRow(bytesPerRow, 0);
            for (size_t j = 0; j < n; ++j) {
                bool b = getBit(rows[r], perm[j]);
                if (b) setBit(newRow, j, true);
            }
            res.setRowRaw(r, newRow);
        }
        return res;
    }

    vector<unsigned char> permuteRow(size_t rowIndex, const vector<int>& perm) const {
        vector<unsigned char> newRow((n + 7) >> 3, 0);
        const auto& row = rows[rowIndex];
        for (size_t j = 0; j < n; ++j) {
            bool b = getBit(row, perm[j]);
            if (b) setBit(newRow, j, true);
        }
        return newRow;
    }

    // Строит матрицу D = T(A, B)
    static BoolMatrix buildDMatrix_T(const BoolMatrix& A, const BoolMatrix& B) {
        size_t m = A.getRowCount();
        size_t n = A.getColumnCount();
        size_t bytesPerRow = (n + 7) >> 3;
        BoolMatrix D(n, n);

        for (size_t j = 0; j < n; ++j) {
            vector<unsigned char> drow(bytesPerRow, 0xFF);
            for (size_t i = 0; i < m; ++i) {
                const auto& a_row = A.getRow(i);
                bool b_ij = B.getBit(B.getRow(i), j);
                if (b_ij)
                    for (size_t b = 0; b < bytesPerRow; ++b) drow[b] &= a_row[b];
                else
                    for (size_t b = 0; b < bytesPerRow; ++b) drow[b] &= (unsigned char)(~a_row[b]);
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

////////////////////////////////////////////////////////////////////////////////
// g — случайная биекция
////////////////////////////////////////////////////////////////////////////////
using gFunc = function<vector<unsigned char>(const vector<unsigned char>&)>;

// Упакованный вектор -> индекс 0..2^n-1
static uint32_t packedRowToIndex(const vector<unsigned char>& row, size_t n_bits) {
    size_t bytesPerRow = (n_bits + 7) >> 3;
    uint32_t idx = 0;
    size_t bits = 0;
    for (size_t b = 0; b < bytesPerRow && bits < n_bits; ++b) {
        unsigned char byte = row[b];
        for (int bitPos = 7; bitPos >= 0 && bits < n_bits; --bitPos, ++bits)
            idx = (idx << 1) | ((byte >> bitPos) & 1u);
    }
    return idx;
}

// Индекс -> упакованный вектор
static vector<unsigned char> indexToPackedRow(uint32_t idx, size_t n_bits) {
    size_t bytesPerRow = (n_bits + 7) >> 3;
    vector<unsigned char> out(bytesPerRow, 0);
    for (size_t pos = 0; pos < n_bits; ++pos) {
        uint32_t shift = (uint32_t)(n_bits - 1 - pos);
        if ((idx >> shift) & 1u)
            out[pos >> 3] |= (1 << (7 - (pos & 7)));
    }
    return out;
}

struct Bijection { gFunc g, g_inv; };

Bijection make_random_bijection_g(size_t n_bits, mt19937& rng) {
    const size_t N = 1u << n_bits;
    vector<uint32_t> perm(N);
    iota(perm.begin(), perm.end(), 0);
    for (uint32_t i = N - 1; i > 0; --i) {
        uniform_int_distribution<uint32_t> dist(0, i);
        swap(perm[i], perm[dist(rng)]);
    }
    vector<uint32_t> perm_inv(N);
    for (uint32_t i = 0; i < N; ++i)
        perm_inv[perm[i]] = i;

    gFunc g = [perm, n_bits](const vector<unsigned char>& row) {
        return indexToPackedRow(perm[packedRowToIndex(row, n_bits)], n_bits);
        };
    gFunc g_inv = [perm_inv, n_bits](const vector<unsigned char>& row) {
        return indexToPackedRow(perm_inv[packedRowToIndex(row, n_bits)], n_bits);
        };
    return { g, g_inv };
}

/////////////////////////////////////////////////////////////////////////
// Вспомогательные функции
/////////////////////////////////////////////////////////////////////////
string pairKey(const vector<int>& p1, const vector<size_t>& p2) {
    string s;
    for (int v : p1) { s += to_string(v); s.push_back(','); }
    s.push_back('|');
    for (size_t v : p2) { s += to_string(v); s.push_back(','); }
    return s;
}

void printPerm1based(const vector<int>& p) {
    for (size_t i = 0; i < p.size(); ++i)
        cout << (p[i] + 1) << (i + 1 < p.size() ? ' ' : '\n');
}
void printPerm1based(const vector<size_t>& p) {
    for (size_t i = 0; i < p.size(); ++i)
        cout << (p[i] + 1) << (i + 1 < p.size() ? ' ' : '\n');
}

void backtrack_pi2(const vector<vector<size_t>>& options,
    vector<size_t>& cur, vector<char>& used,
    size_t pos, vector<vector<size_t>>& out) {
    if (pos == options.size()) { out.push_back(cur); return; }
    for (size_t cand : options[pos]) {
        if (cand >= used.size() || used[cand]) continue;
        used[cand] = 1;
        cur[pos] = cand;
        backtrack_pi2(options, cur, used, pos + 1, out);
        used[cand] = 0;
    }
}

bool isSubstitutionMatrix(const BoolMatrix& D) {
    size_t n = D.getColumnCount();
    unordered_map<string, vector<size_t>> rowGroups;
    for (size_t i = 0; i < n; ++i) {
        auto row = D.getRow(i);
        string key;
        for (size_t j = 0; j < n; ++j)
            key += D.getBit(row, j) ? '1' : '0';
        rowGroups[key].push_back(i);
    }
    for (const auto& group : rowGroups) {
        size_t classSize = group.second.size();
        size_t rowWeight = 0;
        auto sampleRow = D.getRow(group.second[0]);
        for (size_t j = 0; j < n; ++j)
            if (D.getBit(sampleRow, j)) rowWeight++;
        if (classSize != rowWeight) return false;
    }
    return true;
}

////////////////////////////////////////////////////////////////////////////////
// Атака
////////////////////////////////////////////////////////////////////////////////
void attack_four_params(
    const BoolMatrix& P,
    const BoolMatrix& C,
    const gFunc& g_inv,
    const vector<int>& truePi1,
    const vector<size_t>& truePi2,
    const vector<unsigned char>& trueB,
    const vector<unsigned char>& trueD)
{
    size_t n = P.getColumnCount();
    size_t m = P.getRowCount();
    size_t bytes = (n + 7) >> 3;
    bool foundTrueKey = false;

    using BD = pair<vector<unsigned char>, vector<unsigned char>>;
    map<string, vector<BD>> groups;

    auto start = Clock::now();

    //Вычисление P_i xor P_m и их весов
    auto Pm = P.getRow(m - 1);
    vector<vector<unsigned char>> Pxor(m - 1);
    vector<size_t> weights(m - 1);

    for (size_t i = 0; i < m - 1; i++) {
        auto Pi = P.getRow(i);
        vector<unsigned char> row(bytes);
        for (size_t b = 0; b < bytes; b++) row[b] = Pi[b] ^ Pm[b];
        Pxor[i] = row;
        weights[i] = BoolMatrix::weight(row);
    }

    BoolMatrix PxorMatrix(m - 1, n);
    for (size_t i = 0; i < m - 1; i++)
        PxorMatrix.setRowRaw(i, Pxor[i]);

    //Перебор pi2
    vector<size_t> pi2(n);
    iota(pi2.begin(), pi2.end(), 0);

    do {
        //Перебор d
        uint64_t totalD = 1ULL << n;

        for (uint64_t mask = 0; mask < totalD; mask++) {
            vector<unsigned char> d(bytes, 0);
            for (size_t j = 0; j < n; j++)
                if (mask & (1ULL << j))
                    d[j >> 3] |= (1 << (7 - (j & 7)));

            //Q_i = g^-1( pi2^-1(C_i) xor d )
            vector<vector<unsigned char>> Q(m);
            bool fail = false;

            for (size_t i = 0; i < m; i++) {
                auto Ci = C.getRow(i);

                // Применяем pi2^-1: result[pi2[j]] = Ci[j]
                vector<unsigned char> after_pi2inv(bytes, 0);
                for (size_t j = 0; j < n; j++) {
                    size_t dst = pi2[j];
                    bool bitv = (Ci[j >> 3] >> (7 - (j & 7))) & 1;
                    if (bitv)
                        after_pi2inv[dst >> 3] |= (1 << (7 - (dst & 7)));
                }

                for (size_t b = 0; b < bytes; b++)
                    after_pi2inv[b] ^= d[b];

                Q[i] = g_inv(after_pi2inv);
            }

            //Q_i xor Q_m + фильтрация по весу
            BoolMatrix Qxor(m - 1, n);
            for (size_t i = 0; i < m - 1; i++) {
                vector<unsigned char> qxor(bytes);
                for (size_t b = 0; b < bytes; b++)
                    qxor[b] = Q[i][b] ^ Q[m - 1][b];

                if (BoolMatrix::weight(qxor) != weights[i]) { fail = true; break; }
                Qxor.setRowRaw(i, qxor);
            }
            if (fail) continue;

            //D = T(P_xor, Q_xor)
            BoolMatrix D = BoolMatrix::buildDMatrix_T(PxorMatrix, Qxor);
            if (!isSubstitutionMatrix(D)) continue;

            //Восстановление pi1
            vector<int>  current(n, -1);
            vector<bool> used(n, false);

            function<void(int)> dfs = [&](int row) {
                if (row == (int)n) {
                    // pi1^-1(Q_m): result[current[j]] = Q[m-1][j]
                    vector<unsigned char> pi1inv_Qm(bytes, 0);
                    for (size_t j = 0; j < n; j++) {
                        size_t dst = current[j];
                        bool bitv = (Q[m - 1][j >> 3] >> (7 - (j & 7))) & 1;
                        if (bitv)
                            pi1inv_Qm[dst >> 3] |= (1 << (7 - (dst & 7)));
                    }

                    // b = pi1^-1(Q_m) xor P_m
                    auto Pm_row = P.getRow(m - 1);
                    vector<unsigned char> b(bytes);
                    for (size_t k = 0; k < bytes; k++)
                        b[k] = pi1inv_Qm[k] ^ Pm_row[k];

                    string key;
                    for (int v : current) key += to_string(v + 1) + ",";
                    key += "|";
                    for (size_t v : pi2)  key += to_string(v + 1) + ",";
                    groups[key].push_back({ b, d });

                    if (current == truePi1 && pi2 == truePi2 &&
                        b == trueB && d == trueD)
                        foundTrueKey = true;
                    return;
                }

                auto r = D.getRow(row);
                for (size_t col = 0; col < n; col++) {
                    if (D.getBit(r, col) && !used[col]) {
                        current[row] = (int)col;
                        used[col] = true;
                        dfs(row + 1);
                        used[col] = false;
                    }
                }
                };

            dfs(0);
        }

    } while (next_permutation(pi2.begin(), pi2.end()));

    //Вывод
    cout << "\nFOUND SOLUTIONS\n";
    if (groups.empty()) cout << "  (none)\n";

    for (auto& entry : groups) {
        string pi1_str = entry.first.substr(0, entry.first.find('|'));
        string pi2_str = entry.first.substr(entry.first.find('|') + 1);
        cout << "\npi1: " << pi1_str << "\n";
        cout << "pi2: " << pi2_str << "\n";

        set<pair<string, string>> seen;
        for (auto& bd : entry.second) {
            string bs, ds;
            for (size_t i = 0; i < n; i++)
                bs += ((bd.first[i >> 3] >> (7 - (i & 7))) & 1) ? '1' : '0';
            for (size_t i = 0; i < n; i++)
                ds += ((bd.second[i >> 3] >> (7 - (i & 7))) & 1) ? '1' : '0';
            if (seen.insert({ bs, ds }).second) {
                cout << "  b: " << bs << "\n";
                cout << "  d: " << ds << "\n";
            }
        }
    }

    cout << (foundTrueKey ? "true key found\n" : "true key not found\n");

    auto end = Clock::now();
    cout << "\nElapsed ms: "
        << chrono::duration_cast<chrono::milliseconds>(end - start).count()
        << "\n";
}

////////////////////////////////////////////////////////////////////////////////
//вывод таблицы g
////////////////////////////////////////////////////////////////////////////////
void print_g_mapping(const gFunc& g, size_t n_bits) {
    const size_t N = 1u << n_bits;
    cout << "\n=== Mapping of g(x) for all " << N << " inputs ===\n";
    for (uint32_t i = 0; i < N; ++i) {
        auto input = indexToPackedRow(i, n_bits);
        auto output = g(input);
        for (size_t b = 0; b < n_bits; ++b)
            cout << (((input[b >> 3] >> (7 - (b & 7))) & 1) ? '1' : '0');
        cout << "  ->  ";
        for (size_t b = 0; b < n_bits; ++b)
            cout << (((output[b >> 3] >> (7 - (b & 7))) & 1) ? '1' : '0');
        cout << '\n';
    }
}

/////////////////////////////////////////////////////////////////////////////
// main
/////////////////////////////////////////////////////////////////////////////
int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    mt19937 rng(random_device{}());
    uniform_int_distribution<int> bit(0, 1);

    int m = 0, n = 0;
    cout << "Enter number of rows m: "; cin >> m;
    cout << "Enter number of columns n: "; cin >> n;

    size_t bytes = (n + 7) >> 3;

    //Генерация матрицы P
    BoolMatrix P(m, n);
    for (size_t i = 0; i < (size_t)m; ++i) {
        vector<unsigned char> row(bytes, 0);
        for (size_t j = 0; j < (size_t)n; ++j)
            if (bit(rng)) row[j >> 3] |= (1 << (7 - (j & 7)));
        P.setRowRaw(i, row);
    }

    cout << "\nMatrix P:\n";
    P.printMatrix();

    //Генерация перестановок
    vector<int>    truePi1(n); iota(truePi1.begin(), truePi1.end(), 0); shuffle(truePi1.begin(), truePi1.end(), rng);
    vector<size_t> truePi2(n); iota(truePi2.begin(), truePi2.end(), 0); shuffle(truePi2.begin(), truePi2.end(), rng);

    //Генерация b и d
    vector<unsigned char> d(bytes, 0);
    vector<unsigned char> b(bytes, 0);
    for (size_t i = 0; i < (size_t)n; ++i) {
        if (bit(rng)) d[i >> 3] |= (1 << (7 - (i & 7)));
        if (bit(rng)) b[i >> 3] |= (1 << (7 - (i & 7)));
    }

    cout << "\nTrue parameters:\n";
    cout << "pi1: "; printPerm1based(truePi1);
    cout << "pi2: "; printPerm1based(truePi2);
    cout << "b: ";
    for (size_t i = 0; i < (size_t)n; ++i)
        cout << ((b[i >> 3] >> (7 - (i & 7))) & 1);
    cout << "\n";
    cout << "d: ";
    for (size_t i = 0; i < (size_t)n; ++i)
        cout << ((d[i >> 3] >> (7 - (i & 7))) & 1);
    cout << "\n";

    //Генерация g
    auto bij = make_random_bijection_g(n, rng);
    gFunc g = bij.g;
    gFunc g_inv = bij.g_inv;

    //C = pi2( g(pi1(P xor b)) xor d )
    BoolMatrix C(m, n);
    for (size_t i = 0; i < (size_t)m; ++i) {

        //P_i xor b
        auto row = P.getRow(i);
        for (size_t k = 0; k < bytes; ++k) row[k] ^= b[k];

        //pi1
        vector<unsigned char> afterPi1(bytes, 0);
        for (size_t j = 0; j < (size_t)n; ++j) {
            size_t src = truePi1[j];
            bool bitv = (row[src >> 3] >> (7 - (src & 7))) & 1;
            if (bitv) afterPi1[j >> 3] |= (1 << (7 - (j & 7)));
        }

        //g
        auto afterg = g(afterPi1);

        //xor d
        for (size_t k = 0; k < bytes; ++k) afterg[k] ^= d[k];

        //pi2
        vector<unsigned char> afterPi2(bytes, 0);
        for (size_t j = 0; j < (size_t)n; ++j) {
            size_t src = truePi2[j];
            bool bitv = (afterg[src >> 3] >> (7 - (src & 7))) & 1;
            if (bitv) afterPi2[j >> 3] |= (1 << (7 - (j & 7)));
        }

        C.setRowRaw(i, afterPi2);
    }

    cout << "\nMatrix C:\n";
    C.printMatrix();

    cout << "\nRunning attack...\n";
    attack_four_params(P, C, g_inv, truePi1, truePi2, b, d);

    return 0;
}
