#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

constexpr int GRID = 22; // indices 0..21; active cells in [2..17]

int rot90_blk(int m) {
    int res = 0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            int src = (2 - c) * 3 + r;
            if ((m >> src) & 1) {
                res |= 1 << (r * 3 + c);
            }
        }
    }
    return res;
}

int flip_blk(int m) {
    int res = 0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            int src = r * 3 + (2 - c);
            if ((m >> src) & 1) {
                res |= 1 << (r * 3 + c);
            }
        }
    }
    return res;
}

struct OrbitTable {
    std::array<int, 512> blk_to_oid{};
    std::array<int, 102> orb_pop{};
    std::array<std::vector<int>, 102> orb_members{};

    OrbitTable() {
        std::vector<int> reps;
        std::array<int, 512> min_rep{};
        for (int m = 1; m < 512; ++m) {
            int best = m;
            int cur = m;
            for (int t = 0; t < 4; ++t) {
                best = std::min(best, cur);
                best = std::min(best, flip_blk(cur));
                cur = rot90_blk(cur);
            }
            min_rep[m] = best;
            if (best == m) reps.push_back(m);
        }
        std::sort(reps.begin(), reps.end());
        std::array<int, 512> rep_to_oid{};
        for (size_t i = 0; i < reps.size(); ++i) {
            int oid = static_cast<int>(i) + 1;
            rep_to_oid[reps[i]] = oid;
            orb_pop[oid] = __builtin_popcount(reps[i]);
        }
        blk_to_oid[0] = 0;
        for (int m = 1; m < 512; ++m) {
            int oid = rep_to_oid[min_rep[m]];
            blk_to_oid[m] = oid;
            orb_members[oid].push_back(m);
        }
    }
};

struct Pattern {
    int H = 14;
    int W = 15;
    std::array<std::array<uint8_t, GRID>, GRID> grid{};
    std::array<std::array<uint16_t, GRID>, GRID> bmask{};
    std::array<int, 102> cnt{};
    std::vector<std::pair<int, int>> live_cells;
    std::array<std::array<int, GRID>, GRID> live_pos{};
    int missing = 101;

    void init_empty(int h, int w) {
        H = h;
        W = w;
        for (auto& row : grid) row.fill(0);
        for (auto& row : bmask) row.fill(0);
        for (auto& row : live_pos) row.fill(-1);
        cnt.fill(0);
        live_cells.clear();
        missing = 101;
    }

    void toggle(int r, int c, const OrbitTable& ot, const std::array<int, 102>& weights, int64_t& w_loss) {
        uint8_t nv = grid[r][c] ^ 1;
        grid[r][c] = nv;
        if (nv) {
            live_pos[r][c] = static_cast<int>(live_cells.size());
            live_cells.emplace_back(r, c);
        } else {
            int pos = live_pos[r][c];
            auto back = live_cells.back();
            live_cells[pos] = back;
            live_pos[back.first][back.second] = pos;
            live_cells.pop_back();
            live_pos[r][c] = -1;
        }
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                int bit = (1 - dr) * 3 + (1 - dc);
                uint16_t om = bmask[rr][cc];
                uint16_t nm = om ^ static_cast<uint16_t>(1 << bit);
                bmask[rr][cc] = nm;
                int o1 = ot.blk_to_oid[om];
                if (o1) {
                    if (--cnt[o1] == 0) {
                        ++missing;
                        w_loss += weights[o1];
                    }
                }
                int o2 = ot.blk_to_oid[nm];
                if (o2) {
                    if (cnt[o2]++ == 0) {
                        --missing;
                        w_loss -= weights[o2];
                    }
                }
            }
        }
    }

    int64_t recompute_wloss(const std::array<int, 102>& weights) const {
        int64_t s = 0;
        for (int o = 1; o <= 101; ++o) {
            if (cnt[o] == 0) s += weights[o];
        }
        return s;
    }

    std::string to_rle() const {
        int min_r = GRID, max_r = -1, min_c = GRID, max_c = -1;
        for (auto [r, c] : live_cells) {
            min_r = std::min(min_r, r);
            max_r = std::max(max_r, r);
            min_c = std::min(min_c, c);
            max_c = std::max(max_c, c);
        }
        if (max_r < min_r) return "x = 0, y = 0, rule = B/S012345678\n!";
        std::ostringstream oss;
        oss << "x = " << (max_c - min_c + 1) << ", y = " << (max_r - min_r + 1)
            << ", rule = B/S012345678\n";
        for (int r = min_r; r <= max_r; ++r) {
            int last_c = max_c;
            while (last_c >= min_c && grid[r][last_c] == 0) --last_c;
            int c = min_c;
            while (c <= last_c) {
                uint8_t cur = grid[r][c];
                int len = 1;
                while (c + len <= last_c && grid[r][c + len] == cur) ++len;
                if (len > 1) oss << len;
                oss << (cur ? 'o' : 'b');
                c += len;
            }
            oss << (r < max_r ? '$' : '!');
        }
        return oss.str();
    }
};

std::vector<std::pair<int, int>> parse_rle_body(const std::string& body, int off_r, int off_c) {
    std::vector<std::pair<int, int>> cells;
    int r = 0, c = 0, num = 0;
    for (char ch : body) {
        if (ch >= '0' && ch <= '9') {
            num = num * 10 + (ch - '0');
        } else {
            int cnt = num > 0 ? num : 1;
            num = 0;
            if (ch == 'b') {
                c += cnt;
            } else if (ch == 'o') {
                for (int k = 0; k < cnt; ++k) cells.emplace_back(off_r + r, off_c + c++);
            } else if (ch == '$') {
                r += cnt;
                c = 0;
            } else if (ch == '!') {
                break;
            }
        }
    }
    return cells;
}

const std::array<std::string, 6> SEED_RLES = {
    "6bo$7bo$5b3o2bo$2b5ob2obo$2b4ob3o2bo$2ob4o3bo$4bob3ob5o$2bo4bobo2bo$5b6obo$4b2obob2o$3bob3obo$4bo$3bob3obo$4bo$5bobo!",
    "5bo$7b2o$3b2obo$3bobob2obo$3b2obo4bo$b3ob2obob3o$o3b2o2bob2o$2b5obobo2bo$ob3ob5obobo$2b5obo2b2o$3b2o2b2obobo$7b3o$6bo2bo!",
    "7bobo$7bobo$2bobobob4o$bo5bo3b2o$o2b2obob4o$2b2o4bobo$bo2b8obo$4b3obob2obo$3b5obo3bo$2bob2ob2o2b2o$4bo2b3o$4bobob2o$6b2o!",
    "6b2o$bo4bob3o$4bob4o$3b6o$2bobob3obobo$bob4o4b3o$2bob3obobo$2obob2o2b2o$bobo3b3o2bo$bobob3o3bo$5bob4o$3bo4bo$6bobo!",
    "6b2o3b2o$6bob3o$4bob4obo$3b6o$2bobob3obo$bob4o$2bob3obobo$bobob2o2b2o$2obo3b3o2bo$bobob3o3bo$5bob4o$3bo4bo2b2o$8bo2bo!",
    "5bob2o3bo$7bobo2bo$5b2ob5o$5bo2bobo2bo$3b4ob5o$2b3o3bobo$2b2o2b4ob2o$bo2bob5o$4bob3ob2o$obobobobo2bo$7bobo3bo$4bobobobo$11bo!",
};

} // namespace

int main(int argc, char** argv) {
    int seconds = 90;
    int num_threads = 4;
    std::string out_path = "results/upper_bound_candidates.txt";
    if (argc >= 2) seconds = std::stoi(argv[1]);
    if (argc >= 3) num_threads = std::stoi(argv[2]);
    if (argc >= 4) out_path = argv[3];

    OrbitTable ot;
    std::mutex io_mtx;
    std::unordered_set<std::string> seen_endemic_rles;
    std::unordered_set<std::string> seen_miss1_rles;
    std::unordered_set<std::string> seen_new68_rles;
    for (int bi = 0; bi < 3; ++bi) {
        Pattern bp;
        bp.init_empty(16, 16);
        std::array<int, 102> uw{};
        int64_t dummy = 0;
        for (auto [r, c] : parse_rle_body(SEED_RLES[bi], 2, 2)) bp.toggle(r, c, ot, uw, dummy);
        seen_new68_rles.insert(bp.to_rle());
    }
    int logged_miss1_count = 0;
    int logged_new68_count = 0;
    std::atomic<int> best_target_k{67};
    std::atomic<int> global_best_missing_at_k{101};
    std::atomic<uint64_t> total_68_basins{0};
    std::atomic<bool> stop_flag{false};

    auto start_tp = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    const std::vector<std::pair<int, int>> boxes = {
        {13, 14}, {14, 13}, {14, 14}, {15, 13}, {14, 15}, {15, 15}
    };

    for (int tid = 0; tid < num_threads; ++tid) {
        workers.emplace_back([&, tid]() {
            std::mt19937_64 rng(0x9E3779B97F4A7C15ULL * (tid + 1) + 202612077ULL);
            std::uniform_real_distribution<double> uni01(0.0, 1.0);
            std::array<int, 102> weights{};
            weights.fill(1);
            Pattern p;
            uint64_t restart = 0;
            uint64_t prune_cooldown = 0;

            auto log_endemic = [&](const Pattern& pat) {
                std::string rle = pat.to_rle();
                int cur_k = static_cast<int>(pat.live_cells.size());
                std::lock_guard<std::mutex> lk(io_mtx);
                if (seen_endemic_rles.insert(rle).second) {
                    std::cout << "[THREAD " << tid << "] FOUND ENDEMIC PATTERN WITH K=" << cur_k
                              << "!\n" << rle << std::endl;
                    std::ofstream ofs(out_path, std::ios::app);
                    ofs << "# ENDEMIC K=" << cur_k << "\n" << rle << "\n\n";
                    int prev = best_target_k.load();
                    while (cur_k - 1 < prev && !best_target_k.compare_exchange_weak(prev, cur_k - 1)) {}
                    if (cur_k <= prev) global_best_missing_at_k.store(101);
                }
            };

            auto try_prune_from_k_plus_1 = [&](Pattern& pat, int target_k, int64_t& wl, bool do_2off1on) -> bool {
                auto snap = pat.live_cells;
                // 1. All 1-cell deletions
                for (auto [r, c] : snap) {
                    pat.toggle(r, c, ot, weights, wl);
                    if (pat.missing == 0) {
                        log_endemic(pat);
                        pat.toggle(r, c, ot, weights, wl);
                        return true;
                    }
                    pat.toggle(r, c, ot, weights, wl);
                }
                if (!do_2off1on) return false;
                // 2. 2-off-1-on local reductions for pairs within Chebyshev distance <= 3
                for (size_t i = 0; i < snap.size(); ++i) {
                    auto [r1, c1] = snap[i];
                    for (size_t j = i + 1; j < snap.size(); ++j) {
                        auto [r2, c2] = snap[j];
                        if (std::abs(r1 - r2) > 3 || std::abs(c1 - c2) > 3) continue;
                        pat.toggle(r1, c1, ot, weights, wl);
                        pat.toggle(r2, c2, ot, weights, wl);
                        if (pat.missing <= 4) {
                            int r_lo = std::max(2, std::min(r1, r2) - 2);
                            int r_hi = std::min(1 + pat.H, std::max(r1, r2) + 2);
                            int c_lo = std::max(2, std::min(c1, c2) - 2);
                            int c_hi = std::min(1 + pat.W, std::max(c1, c2) + 2);
                            for (int nr = r_lo; nr <= r_hi; ++nr) {
                                for (int nc = c_lo; nc <= c_hi; ++nc) {
                                    if (pat.grid[nr][nc]) continue;
                                    pat.toggle(nr, nc, ot, weights, wl);
                                    if (pat.missing == 0) {
                                        log_endemic(pat);
                                        pat.toggle(nr, nc, ot, weights, wl);
                                        pat.toggle(r2, c2, ot, weights, wl);
                                        pat.toggle(r1, c1, ot, weights, wl);
                                        return true;
                                    }
                                    pat.toggle(nr, nc, ot, weights, wl);
                                }
                            }
                        }
                        pat.toggle(r2, c2, ot, weights, wl);
                        pat.toggle(r1, c1, ot, weights, wl);
                    }
                }
                return false;
            };

            while (!stop_flag.load(std::memory_order_relaxed)) {
                auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_tp).count();
                if (elapsed >= seconds) break;

                int target_k = best_target_k.load(std::memory_order_relaxed);
                auto [H, W] = boxes[(restart + tid) % boxes.size()];
                if (restart % 3 != 2) {
                    H = 15;
                    W = 15;
                    p.init_empty(H, W);
                    weights.fill(1);
                    int64_t wl = 101;
                    int rle_idx = (restart + tid) % SEED_RLES.size();
                    auto cells = parse_rle_body(SEED_RLES[rle_idx], 2, 2);
                    for (auto [r, c] : cells) {
                        if (r >= 2 && r < 2 + H && c >= 2 && c < 2 + W) {
                            p.toggle(r, c, ot, weights, wl);
                        }
                    }
                    // 1 random swap perturbation so threads start near the missing=0 manifold
                    if (!p.live_cells.empty()) {
                        int li = rng() % p.live_cells.size();
                        int r1s = p.live_cells[li].first;
                        int c1s = p.live_cells[li].second;
                        int r2s = 2 + (rng() % H);
                        int c2s = 2 + (rng() % W);
                        if (!p.grid[r2s][c2s]) {
                            p.toggle(r1s, c1s, ot, weights, wl);
                            p.toggle(r2s, c2s, ot, weights, wl);
                        }
                    }
                } else {
                    p.init_empty(H, W);
                    weights.fill(1);
                    int64_t wl = 101;
                    std::vector<std::pair<int, int>> all_pos;
                    all_pos.reserve(H * W);
                    for (int r = 2; r < 2 + H; ++r) {
                        for (int c = 2; c < 2 + W; ++c) all_pos.emplace_back(r, c);
                    }
                    std::shuffle(all_pos.begin(), all_pos.end(), rng);
                    for (int i = 0; i < target_k + 1; ++i) {
                        p.toggle(all_pos[i].first, all_pos[i].second, ot, weights, wl);
                    }
                }

                int64_t w_loss = p.recompute_wloss(weights);
                int best_local_miss = p.missing;
                int no_imp_paws = 0;
                constexpr uint64_t STEPS_PER_RESTART = 15000000;

                for (uint64_t step = 0; step < STEPS_PER_RESTART; ++step) {
                    if ((step & 4095ULL) == 0) {
                        auto el = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_tp).count();
                        if (el >= seconds || best_target_k.load(std::memory_order_relaxed) < target_k) break;
                    }

                    int cur_live = static_cast<int>(p.live_cells.size());
                    double phase = 0.5 * (1.0 - std::cos(2.0 * 3.141592653589793 * (step % 250000ULL) / 250000.0));
                    double pop_w = 0.35 + 2.50 * phase;
                    double progress = static_cast<double>(step) / STEPS_PER_RESTART;
                    double temp = 1.10 * (1.0 - progress) + 0.18;

                    double old_cost = static_cast<double>(w_loss) + pop_w * static_cast<double>(std::max(0, cur_live - target_k));

                    bool do_swap = ((step & 3ULL) != 0) && !p.live_cells.empty();
                    int r1 = -1, c1 = -1, r2 = -1, c2 = -1;

                    if (!do_swap) {
                        if (cur_live >= target_k + 1 && !p.live_cells.empty()) {
                            int li = rng() % p.live_cells.size();
                            r1 = p.live_cells[li].first;
                            c1 = p.live_cells[li].second;
                        } else if (cur_live <= target_k - 1) {
                            r1 = 2 + (rng() % H);
                            c1 = 2 + (rng() % W);
                            if (p.grid[r1][c1]) continue;
                        } else {
                            if (step & 4ULL) {
                                int li = rng() % p.live_cells.size();
                                r1 = p.live_cells[li].first;
                                c1 = p.live_cells[li].second;
                            } else {
                                r1 = 2 + (rng() % H);
                                c1 = 2 + (rng() % W);
                                if (p.grid[r1][c1]) continue;
                            }
                        }
                        p.toggle(r1, c1, ot, weights, w_loss);
                    } else {
                        int li = rng() % p.live_cells.size();
                        r1 = p.live_cells[li].first;
                        c1 = p.live_cells[li].second;
                        r2 = 2 + (rng() % H);
                        c2 = 2 + (rng() % W);
                        if (step & 1) {
                            int li2 = rng() % p.live_cells.size();
                            int nr = p.live_cells[li2].first + static_cast<int>(rng() % 5) - 2;
                            int nc = p.live_cells[li2].second + static_cast<int>(rng() % 5) - 2;
                            if (nr >= 2 && nr < 2 + H && nc >= 2 && nc < 2 + W) {
                                r2 = nr;
                                c2 = nc;
                            }
                        }
                        if (p.grid[r2][c2]) continue;
                        p.toggle(r1, c1, ot, weights, w_loss);
                        p.toggle(r2, c2, ot, weights, w_loss);
                    }

                    int new_live = static_cast<int>(p.live_cells.size());
                    double new_cost = static_cast<double>(w_loss) + pop_w * static_cast<double>(std::max(0, new_live - target_k));
                    double delta = new_cost - old_cost;
                    bool accept = (delta <= 0.0) || (uni01(rng) < std::exp(-delta / temp));

                    if (accept) {
                        if (p.missing == 0) {
                            if (new_live <= target_k) {
                                log_endemic(p);
                                break;
                            } else if (new_live == target_k + 1) {
                                total_68_basins.fetch_add(1, std::memory_order_relaxed);
                                if (new_live == 68) {
                                    std::lock_guard<std::mutex> lk(io_mtx);
                                    if (logged_new68_count < 12) {
                                        std::string rle68 = p.to_rle();
                                        if (seen_new68_rles.insert(rle68).second) {
                                            ++logged_new68_count;
                                            std::ofstream ofs68("results/new_68_endemic.txt", std::ios::app);
                                            ofs68 << "# ENDEMIC_68 #" << logged_new68_count << "\n" << rle68 << "\n\n";
                                        }
                                    }
                                }
                                bool do_2off = (prune_cooldown == 0);
                                if (do_2off) prune_cooldown = 500;
                                if (try_prune_from_k_plus_1(p, target_k, w_loss, do_2off)) {
                                    break;
                                }
                            }
                        } else if (new_live <= target_k) {
                            if (p.missing == 1 && target_k == best_target_k.load(std::memory_order_relaxed)) {
                                std::lock_guard<std::mutex> lk(io_mtx);
                                if (logged_miss1_count < 25) {
                                    std::string rle = p.to_rle();
                                    if (seen_miss1_rles.insert(rle).second) {
                                        ++logged_miss1_count;
                                        std::ofstream ofs(out_path, std::ios::app);
                                        ofs << "# NEAR_MISS K=" << new_live << " missing=1\n" << rle << "\n\n";
                                    }
                                }
                            }
                            int prev_m = global_best_missing_at_k.load();
                            if (p.missing < prev_m && target_k == best_target_k.load()) {
                                if (global_best_missing_at_k.compare_exchange_strong(prev_m, p.missing)) {
                                    std::lock_guard<std::mutex> lk(io_mtx);
                                    std::cout << "[THREAD " << tid << "] K=" << new_live
                                              << " new best missing=" << p.missing << std::endl;
                                }
                            }
                        }

                        if (p.missing < best_local_miss) {
                            best_local_miss = p.missing;
                            no_imp_paws = 0;
                        } else {
                            ++no_imp_paws;
                        }
                    } else {
                        if (!do_swap) {
                            p.toggle(r1, c1, ot, weights, w_loss);
                        } else {
                            p.toggle(r2, c2, ot, weights, w_loss);
                            p.toggle(r1, c1, ot, weights, w_loss);
                        }
                        ++no_imp_paws;
                    }

                    if (prune_cooldown > 0) --prune_cooldown;

                    if (no_imp_paws >= 4000) {
                        no_imp_paws = 0;
                        if (p.missing > 0) {
                            int max_w = 1;
                            for (int o = 1; o <= 101; ++o) {
                                if (p.cnt[o] == 0) ++weights[o];
                                max_w = std::max(max_w, weights[o]);
                            }
                            if (max_w > 24) {
                                for (int o = 1; o <= 101; ++o) {
                                    weights[o] = std::max(1, weights[o] / 2);
                                }
                            }
                            w_loss = p.recompute_wloss(weights);
                        }
                    }
                }
                ++restart;
            }
        });
    }

    for (auto& th : workers) th.join();
    std::cout << "Search finished. Best target_k=" << best_target_k.load()
              << ", best missing at target_k=" << global_best_missing_at_k.load()
              << ", 68-cell basins visited=" << total_68_basins.load() << std::endl;
    return 0;
}
