// Honour Thesis, MLJ v1.5. Independent fixed-c search on repeated types.
// Derivation and numerical qualifications in bound.md. Binary64, no fast-math.
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <vector>

namespace {
constexpr int J = 8, C = 19;
constexpr double pad = 1e-8;
using Vec = std::array<double, J>;
using Matrix = std::array<Vec, J>;
using std::abs;
using std::max;
using std::min;
using std::sqrt;

struct Box {
    Vec lo{}, hi{};
    double lower = -std::numeric_limits<double>::infinity();
    int branch = -1;
    bool operator<(const Box& b) const {
        if (lower != b.lower) return lower > b.lower;
        return lo > b.lo;
    }
};

struct Search {
    int m, classes;
    long long cap, nodes = 0;
    double L, h, c, tol, beta;
    Vec n{}, arg{};
    Vec t[2][C]{}, u[2][C]{};
    double best = std::numeric_limits<double>::infinity(), terminal = best;
    std::priority_queue<Box> queue;

    // Maximum feasible sum of q_i^2 at fixed total x in type j.
    double R(int j, double x) const {
        const double e = x - n[j], r = e - h * std::floor(e / h);
        return n[j] + (L + 1) * e - r * (h - r);
    }

    // Evaluate by direct differentiation, separately from the enclosure.
    void witness(const Vec& a) {
        double d = 0, v = 0;
        Vec g{};
        for (int b = 0; b < 2; ++b) {
            const double sign = b ? -beta : beta;
            for (int k = 0; k < classes; ++k) {
                double num = 0, den = 0;
                for (int j = 0; j < m; ++j) {
                    num += t[b][k][j] * a[j];
                    den += u[b][k][j] * a[j];
                }
                const double r = num / den;
                d += sign * r;
                for (int j = 0; j < m; ++j)
                    g[j] += sign * (t[b][k][j] - r * u[b][k][j]) / den;
            }
        }
        for (int j = 0; j < m; ++j) v += R(j, a[j]) * g[j] * g[j];
        const double f = d - c * sqrt(v);
        if (!std::isfinite(f)) throw std::runtime_error("nonfinite witness");
        if (f < best) {
            best = f;
            arg = a;
        }
    }

    // Enclose a class difference as one rational function. The cancellations
    // here matter when two segmenters give very similar per-type scores.
    void enclose(Box& box) {
        Vec a{}, w{}, g{}, rem{}, score{};
        Matrix H{}, Herr{};
        double d = 0, err1 = 0, err2 = 0;
        for (int j = 0; j < m; ++j) {
            a[j] = (box.lo[j] + box.hi[j]) * 0.5;
            w[j] = max(a[j] - box.lo[j], box.hi[j] - a[j]);
        }
        for (int k = 0; k < classes; ++k) {
            Vec A[2], B[2];
            double z[2]{};
            for (int b = 0; b < 2; ++b) {
                double num = 0, den = 0;
                for (int j = 0; j < m; ++j) {
                    num += t[b][k][j] * a[j];
                    den += u[b][k][j] * a[j];
                }
                const double r = num / den;
                d += (b ? -beta : beta) * r;
                for (int j = 0; j < m; ++j) {
                    A[b][j] = (t[b][k][j] - r * u[b][k][j]) / den;
                    B[b][j] = u[b][k][j] / den;
                    z[b] += B[b][j] * w[j];
                }
            }
            // Difference away from the centre:
            // (P.delta)/(1+B0.delta) - (V.delta)(Q.delta)/prod(1+Bb.delta).
            const Vec& V = A[1];
            const Vec& B0 = B[0];
            const double s = 1 / (1 - z[0]), l = 1 / (1 - z[1]), f = s * l;
            Vec P, Q, G, W;
            double p = 0, q = 0, v = 0;
            for (int j = 0; j < m; ++j) {
                P[j] = A[0][j] - V[j];
                Q[j] = B0[j] - B[1][j];
                p += abs(P[j]) * w[j];
                q += abs(Q[j]) * w[j];
                v += abs(V[j]) * w[j];
            }
            err1 += beta * (p * z[0] * s + v * q * f);
            err2 += beta * (p * z[0] * z[0] * s + v * q * (f - 1));
            for (int i = 0; i < m; ++i) {
                G[i] = s * B0[i] + l * B[1][i];
                W[i] = abs(V[i]) * q + v * abs(Q[i]);
                g[i] += beta * P[i];
                rem[i] += beta * (abs(P[i]) * z[0] * z[0] * s
                              + p * B0[i] * (s * s - 1)
                              + W[i] * (f - 1) + v * q * f * G[i]);
                score[i] += beta * (abs(P[i]) * z[0] * s + p * B0[i] * s * s
                              + W[i] * f + v * q * f * G[i]);
                for (int j = 0; j <= i; ++j) {
                    const double Aij = P[i] * B0[j] + P[j] * B0[i];
                    const double Bij = V[i] * Q[j] + V[j] * Q[i];
                    H[i][j] -= beta * (Aij + Bij);
                    Herr[i][j] += beta * (
                        abs(Aij) * (s * s - 1) + 2 * p * s * s * s * B0[i] * B0[j]
                        + abs(Bij) * (f - 1)
                        + f * (W[i] * G[j] + W[j] * G[i] + 2 * v * q * G[i] * G[j]));
                }
            }
        }
        for (int i = 0; i < m; ++i) {
            err2 += 0.5 * max(0., -H[i][i]) * w[i] * w[i];
            for (int j = 0; j < i; ++j) {
                H[j][i] = H[i][j];
                Herr[j][i] = Herr[i][j];
                err2 += abs(H[i][j]) * w[i] * w[j];
            }
        }
        const double dlow = d - min(err1, err2);

        Vec r{}, dr{}, dg{}, ga{}, gb{}, product{}, variation{};
        double y = 0, ymin = 0, ymax = 0, E = 0, loss = 0;
        for (int i = 0; i < m; ++i) {
            const double rl = R(i, box.lo[i]), rh = R(i, box.hi[i]);
            r[i] = R(i, a[i]);
            dr[i] = max(r[i] - rl, rh - r[i]);
            dg[i] = rem[i];
            for (int j = 0; j < m; ++j) dg[i] += abs(H[i][j]) * w[j];
            ga[i] = max(0., abs(g[i]) - dg[i]);
            gb[i] = abs(g[i]) + dg[i];
            product[i] = r[i] * g[i];
            variation[i] = dr[i] * abs(g[i]) + rh * dg[i];
            ymin += rl * ga[i] * ga[i];
            ymax += rh * gb[i] * gb[i];
            y += product[i] * g[i];
            loss += abs(g[i]) * w[i];
            E += 2 * abs(product[i]) * rem[i] + 2 * dr[i] * abs(g[i]) * dg[i]
                  + rh * dg[i] * dg[i];
        }
        const double S = sqrt(y), Sl = sqrt(ymin), Sh = sqrt(ymax);
        const double central = d - c * S;
        if (central < best) witness(a);
        const double direct = dlow - loss - c * Sh;
        const bool use_tangent = S > 1e-14;
        const double coef = use_tangent ? c / (2 * S) : 0;
        double tangent = dlow - c * S - coef * E;
        double merit = -1;
        Vec candidate = a;
        for (int j = 0; j < m; ++j) {
            if (box.lo[j] == box.hi[j]) continue;
            double proj = 0, error = 0;
            for (int i = 0; i < m; ++i) {
                proj += product[i] * H[i][j];
                error += abs(product[i]) * Herr[i][j]
                      + variation[i] * (abs(H[i][j]) + Herr[i][j]);
            }
            const double x = box.lo[j], z = box.hi[j];
            const double first = n[j] + h * std::ceil((x - n[j]) / h);
            const double last = n[j] + h * std::floor((z - n[j]) / h);
            // The univariate term is concave between kinks and affine on them.
            const double linear = g[j] - 2 * coef * proj;
            const double weight = coef * g[j] * g[j];
            double term = 0;
            auto probe = [&](double t) {
                const double val = linear * (t - a[j]) - weight * (R(j, t) - r[j]);
                if (val < term) {
                    candidate[j] = t;
                    term = val;
                }
            };
            probe(x);
            probe(z);
            if (first <= last) {
                probe(first);
                if (last > first) probe(last);
            }
            tangent += term;

            // The sign of S times the partial derivative of the objective.
            // R' lies in [2,2L] at every differentiability point.
            if (Sl > 1e-12) {
                const double gl = g[j] - dg[j], gh = g[j] + dg[j];
                const double inc = min(Sl * gl, Sh * gl) - c * (proj + error + L * gb[j] * gb[j]);
                const double dec = max(Sl * gh, Sh * gh) - c * (proj - error + ga[j] * ga[j]);
                if (inc > pad * (1 + Sh)) box.hi[j] = x;
                else if (dec < -pad * (1 + Sh)) box.lo[j] = z;
            }
            if (box.lo[j] == box.hi[j]) continue;
            const double mid = (x + z) * 0.5;
            if (mid <= x || mid >= z) continue;
            const double priority = w[j] * (1e-14 + score[j] + dg[j]
                + c * (error + L * gb[j] * gb[j]) / max(Sh, 1e-14));
            if (priority > merit) {
                box.branch = j;
                merit = priority;
            }
        }
        if (!std::isfinite(direct) || (use_tangent && !std::isfinite(tangent)))
            throw std::runtime_error("nonfinite enclosure");
        const double lower = use_tangent ? max(direct, tangent) : direct;
        box.lower = max(box.lower, lower - pad);
        if (box.lower > central + pad)
            throw std::runtime_error("lower bound exceeds centre value");
        if (box.lower >= best) return;
        if (use_tangent) witness(candidate);
        if (box.lower >= best) return;
        if (box.branch < 0) {
            witness(box.lo);
            if (box.lo == box.hi) {
                // All coordinates fixed. Use this witness's value, or a smaller
                // incumbent already found elsewhere, as the terminal lower end.
                terminal = min(terminal, best - pad);
            } else {
                terminal = min(terminal, box.lower);
            }
        } else {
            queue.push(box);
        }
    }

    void read() {
        if (!(std::cin >> m >> classes >> L >> c >> tol >> cap)
            || m < 1 || m > J || classes < 1 || classes > C
            || (L != 2 && L != 5) || !(c >= 0) || !(tol > 0) || cap < 0)
            throw std::runtime_error("bad header");
        h = L - 1;
        beta = 100. / classes;
        for (int j = 0; j < m; ++j) {
            if (!(std::cin >> n[j]) || n[j] < 1 || std::floor(n[j]) != n[j])
                throw std::runtime_error("bad multiplicity");
            for (int b = 0; b < 2; ++b) {
                for (int k = 0; k < classes; ++k) std::cin >> t[b][k][j];
                for (int k = 0; k < classes; ++k) {
                    if (!(std::cin >> u[b][k][j]) || !(t[b][k][j] >= 0)
                        || !(u[b][k][j] >= t[b][k][j]))
                        throw std::runtime_error("bad counts");
                }
            }
        }
        for (int b = 0; b < 2; ++b) {
            for (int k = 0; k < classes; ++k) {
                double sum = 0;
                for (int j = 0; j < m; ++j) sum += u[b][k][j];
                if (!(sum > 0)) throw std::runtime_error("unsupported class");
            }
        }
    }

    void solve() {
        Box initial;
        for (int j = 0; j < m; ++j) {
            initial.lo[j] = n[j];
            initial.hi[j] = L * n[j];
        }
        for (int mask = 0; mask < (1 << m); ++mask) {
            Vec a{};
            for (int j = 0; j < m; ++j) a[j] = (mask & (1 << j)) ? initial.hi[j] : n[j];
            witness(a);
        }
        // A feasible warm start only. No pruning relies on local optimality.
        for (int pass = 0; pass < 2; ++pass) {
            for (int j = 0; j < m; ++j) {
                Vec a = arg;
                for (int k = 0; k <= n[j]; ++k) {
                    a[j] = n[j] + h * k;
                    witness(a);
                }
            }
        }
        enclose(initial);
        while (!queue.empty() && nodes < cap && queue.top().lower < best - tol) {
            Box b = queue.top();
            queue.pop();
            ++nodes;
            const int j = b.branch;
            const double mid = (b.lo[j] + b.hi[j]) * 0.5;
            Box left = b, right = b;
            left.branch = right.branch = -1;
            left.hi[j] = right.lo[j] = mid;
            enclose(left);
            enclose(right);
        }
        double low = min(terminal, best - pad);
        if (!queue.empty()) low = min(low, queue.top().lower);
        std::cout << std::setprecision(17) << low << ' ' << best << ' ' << nodes;
        for (int j = 0; j < m; ++j) std::cout << ' ' << arg[j];
        std::cout << '\n';
    }
};
}

int main() {
    try {
        Search s;
        s.read();
        s.solve();
    } catch (const std::exception& e) {
        std::cerr << "bracket: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
