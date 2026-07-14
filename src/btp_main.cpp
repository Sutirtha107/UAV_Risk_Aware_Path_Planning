

#include <bits/stdc++.h>
using namespace std;

struct Point { int x, y; };

struct Cell {
    double rc = 0.0;   // Risk cost (0 = safe, 1 = no-fly)
    bool obstacle = false;
};

double euclid(int x1, int y1, int x2, int y2) {
    double dx = double(x1 - x2), dy = double(y1 - y2);
    return sqrt(dx * dx + dy * dy);
}

// GridMap
struct GridMap {
    int n, m;
    vector<Cell> cells;
    GridMap(int n_ = 60, int m_ = 60) : n(n_), m(m_), cells(n_ * m_) {}
    bool valid(int x, int y) const { return x >= 0 && y >= 0 && x < n && y < m; }
    Cell &at(int x, int y) { return cells[x * m + y]; }
    const Cell &at(int x, int y) const { return cells[x * m + y]; }

    void saveRiskCSV(const string &fname) const {
        ofstream f(fname);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < m; ++j) {
                f << cells[i * m + j].rc;
                if (j < m - 1) f << ",";
            }
            f << "\n";
        }
    }
    void savePathCSV(const string &fname, const vector<Point> &path) const {
        ofstream f(fname);
        f << "x,y\n";
        for (auto &p : path) f << p.x << "," << p.y << "\n";
    }
};

// (Gaussian hotspots)
void generate_map(GridMap &gm) {
    double base = 0.05;
    for (int i = 0; i < gm.n; ++i)
        for (int j = 0; j < gm.m; ++j) {
            gm.at(i,j).rc = base;
            gm.at(i,j).obstacle = false;
        }

    vector<pair<int,int>> centers = { {gm.n/4, gm.m/4}, {3*gm.n/4, 3*gm.m/4} };
    double amp = 1.0;
    double sigma = 3.0;
    for (auto &c : centers) {
        int cx = c.first, cy = c.second;
        for (int i = 0; i < gm.n; ++i) {
            for (int j = 0; j < gm.m; ++j) {
                double d2 = double(i - cx) * (i - cx) + double(j - cy) * (j - cy);
                double add = amp * exp(-d2 / (2.0 * sigma * sigma));
                gm.at(i,j).rc = min(1.0, gm.at(i,j).rc + add);
            }
        }
    }
}
//A* / Risk-A* helpers 
struct Node {
    int x,y;
    double g,h,f;
    int parent;
};

struct CompareNode {
    bool operator()(const Node &a, const Node &b) const { return a.f > b.f; }
};

vector<Point> reconstructPath(const vector<int> &parent, int goalIdx, int m) {
    vector<Point> path;
    int cur = goalIdx;
    while (cur != -1) {
        int x = cur / m, y = cur % m;
        path.push_back({x,y});
        cur = parent[cur];
    }
    reverse(path.begin(), path.end());
    return path;
}

// Risk-A* 
vector<Point> riskAStar(GridMap &gm, Point start, Point goal, double k = 0.3) {
    int n = gm.n, m = gm.m; int N = n * m;
    auto idx = [&](int x,int y){ return x * m + y; };

    vector<double> g(N, 1e18);
    vector<int> parent(N, -1);
    vector<char> closed(N, 0);
    priority_queue<Node, vector<Node>, CompareNode> pq;

    int sidx = idx(start.x, start.y);
    g[sidx] = 0.0;
    pq.push({start.x, start.y, 0.0, 0.0, 0});

    int dx[8] = {-1,-1,-1,0,0,1,1,1};
    int dy[8] = {-1,0,1,-1,1,-1,0,1};

    while (!pq.empty()) {
        Node cur = pq.top(); pq.pop();
        int cidx = idx(cur.x, cur.y);
        if (closed[cidx]) continue;
        closed[cidx] = 1;

        if (cur.x == goal.x && cur.y == goal.y) {
            return reconstructPath(parent, cidx, m);
        }

        for (int d = 0; d < 8; ++d) {
            int nx = cur.x + dx[d], ny = cur.y + dy[d];
            if (!gm.valid(nx, ny)) continue;
            if (gm.at(nx, ny).obstacle) continue;

            int nidx = idx(nx, ny);
            double dist = euclid(cur.x, cur.y, nx, ny);

            // trapezoid c(x_cur, x_next) = (rc_cur + rc_next)/2 * dist
            double rc_cur = gm.at(cur.x, cur.y).rc;
            double rc_next = gm.at(nx, ny).rc;
            double c_inc = ((rc_cur + rc_next) / 2.0) * dist;

            double tentative_g = g[cidx] + c_inc;

            if (tentative_g + 1e-12 < g[nidx]) {
                g[nidx] = tentative_g;
                parent[nidx] = cidx;

                // heuristic: 
                double dist_to_goal = euclid(nx, ny, goal.x, goal.y);
                double rc_goal = gm.at(goal.x, goal.y).rc;
                double h = ((rc_next + rc_goal) / 2.0) * dist_to_goal;

                pq.push({nx, ny, tentative_g, h, tentative_g + k * h,});
            }
        }
    }
    return {};
}

// Distance-only A* (baseline)
vector<Point> aStarShortest(GridMap &gm, Point start, Point goal) {
    int n = gm.n, m = gm.m; int N = n * m;
    auto idx = [&](int x,int y){ return x * m + y; };

    struct Node2 { int x,y; double g,h,f; int parent; };
    struct Compare2 { bool operator()(const Node2 &a, const Node2 &b) const { return a.f > b.f; } };

    vector<double> g(N, 1e18);
    vector<int> parent(N, -1);
    vector<char> closed(N, 0);
    priority_queue<Node2, vector<Node2>, Compare2> pq;

    auto heuristic = [&](int x,int y){ return euclid(x,y,goal.x,goal.y); };

    int sidx = idx(start.x, start.y);
    g[sidx] = 0.0;
    pq.push({start.x, start.y, 0.0, heuristic(start.x,start.y), heuristic(start.x,start.y),  -1});

    int dx[8] = {-1,-1,-1,0,0,1,1,1};
    int dy[8] = {-1,0,1,-1,1,-1,0,1};

    while (!pq.empty()) {
        auto cur = pq.top(); pq.pop();
        int cidx = idx(cur.x, cur.y);
        if (closed[cidx]) continue;
        closed[cidx] = 1;

        if (cur.x == goal.x && cur.y == goal.y) {
            vector<Point> path;
            int curidx = cidx;
            while (curidx != -1) {
                path.push_back({curidx / m, curidx % m});
                curidx = parent[curidx];
            }
            reverse(path.begin(), path.end());
            return path;
        }

        for (int d = 0; d < 8; ++d) {
            int nx = cur.x + dx[d], ny = cur.y + dy[d];
            if (!gm.valid(nx, ny)) continue;
            if (gm.at(nx, ny).obstacle) continue;

            int nidx = idx(nx, ny);
            double dist = euclid(cur.x, cur.y, nx, ny);
            double tentative = g[cidx] + dist;

            if (tentative + 1e-12 < g[nidx]) {
                g[nidx] = tentative;
                parent[nidx] = cidx;
                double h = heuristic(nx, ny);
                pq.push({nx, ny, tentative, h, tentative + h, cidx});
            }
        }
    }
    return {};
}


void computeMetrics(const GridMap &gm, const vector<Point> &path,
                    double &pathLen, double &motionCost, double &avgRisk) {
    pathLen = 0.0; motionCost = 0.0; avgRisk = 0.0;
    if (path.size() < 2) return;
    for (size_t i = 1; i < path.size(); ++i) {
        auto a = path[i-1], b = path[i];
        double dist = euclid(a.x, a.y, b.x, b.y);
        pathLen += dist;
        double rc_avg = (gm.at(a.x, a.y).rc + gm.at(b.x, b.y).rc) / 2.0;
        motionCost += rc_avg * dist;
        avgRisk += rc_avg * dist;
    }
    avgRisk = (pathLen > 0.0) ? (avgRisk / pathLen) : 0.0;
}

// Local repair (Borderland-style simplified) 
vector<Point> localRepair(GridMap &gm, const vector<Point> &oldPath, int expand = 5, double k = 0.75) {
    if (oldPath.empty()) return {};
    vector<int> badIdx;
    for (int i = 0; i < (int)oldPath.size(); ++i) {
        auto p = oldPath[i];
        if (gm.at(p.x, p.y).rc >= 0.5 || gm.at(p.x, p.y).obstacle) badIdx.push_back(i);
    }
    if (badIdx.empty()) return oldPath;

    int a = max(0, badIdx.front() - expand);
    int b = min((int)oldPath.size()-1, badIdx.back() + expand);
    auto s = oldPath[a], g = oldPath[b];
    vector<Point> repaired = riskAStar(gm, s, g, k);
    if (repaired.empty()) return oldPath;

    vector<Point> newPath;
    newPath.insert(newPath.end(), oldPath.begin(), oldPath.begin() + a);
    newPath.insert(newPath.end(), repaired.begin(), repaired.end());
    newPath.insert(newPath.end(), oldPath.begin() + b, oldPath.end());
    return newPath;
}

// Main 
int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    cout << "\n=== Adaptive Risk-Aware UAV Path Planning ===\n";

    GridMap gm(60,60);
    generate_map(gm);
    system("mkdir results >nul 2>&1");
    gm.saveRiskCSV("results/risk_map.csv");

    Point start{2,2}, goal{gm.n - 3, gm.m - 3};

    
    auto measure_avg_us = [&](auto fn, int trials)->pair<vector<Point>, double> {
        double total = 0.0;
        vector<Point> last;
        for (int i = 0; i < trials; ++i) {
            auto s = chrono::high_resolution_clock::now();
            last = fn();
            auto e = chrono::high_resolution_clock::now();
            total += chrono::duration<double, std::micro>(e - s).count();
        }
        return { last, total / trials };
    };

    int trials = 50; 

    // A* distance-only
    auto resA = measure_avg_us([&](){ return aStarShortest(gm, start, goal); }, trials);
    vector<Point> path_astar = resA.first;
    double time_astar_us = resA.second;
    double len_astar, cost_astar, risk_astar;
    computeMetrics(gm, path_astar, len_astar, cost_astar, risk_astar);
    cout << "[A*]     avg time = " << time_astar_us << " µs (" << trials << " runs)"
         << " | Length=" << len_astar << " | AvgRisk=" << risk_astar << "\n";
    gm.savePathCSV("results/path_astar.csv", path_astar);

    // RiskA*
    double k = 0.3;
    auto resR = measure_avg_us([&](){ return riskAStar(gm, start, goal, k); }, trials);
    vector<Point> path_riska = resR.first;
    double time_riska_us = resR.second;
    double len_riska, cost_riska, risk_riska;
    computeMetrics(gm, path_riska, len_riska, cost_riska, risk_riska);
    cout << "[RiskA*] avg time = " << time_riska_us << " µs (" << trials << " runs)"
         << " | Length=" << len_riska << " | AvgRisk=" << risk_riska << "\n";
    gm.savePathCSV("results/path_static.csv", path_riska);

    // Simulate hotspot on RiskA* midpoint (dynamic)
    if (path_riska.empty()) {
        cerr << "Error: risk-aware path empty. Exiting.\n";
        return 1;
    }
    Point hotspot = path_riska[path_riska.size()/2];
    cout << "Simulating hotspot at (" << hotspot.x << "," << hotspot.y << ")\n";

    GridMap gm_updated = gm;
    double amp = 1.0, sigma = 3.0;
    for (int i = 0; i < gm.n; ++i) for (int j = 0; j < gm.m; ++j) {
        double d2 = double(i - hotspot.x) * (i - hotspot.x) + double(j - hotspot.y) * (j - hotspot.y);
        double add = amp * exp(-d2 / (2.0 * sigma * sigma));
        gm_updated.at(i,j).rc = min(1.0, gm_updated.at(i,j).rc + add);
        if (gm_updated.at(i,j).rc >= 1.0) gm_updated.at(i,j).obstacle = true;
    }
    gm_updated.saveRiskCSV("results/risk_map_updated.csv");

    // Adaptive local repair (Borderland-style simplified)
    auto resAd = measure_avg_us([&](){ return localRepair(gm_updated, path_riska, 6, 0.7); }, trials);
    vector<Point> path_adaptive = resAd.first;
    double time_adapt_us = resAd.second;
    double len_a, cost_a, risk_a;
    computeMetrics(gm_updated, path_adaptive, len_a, cost_a, risk_a);
    cout << "[Adaptive] avg time = " << time_adapt_us << " µs (" << trials << " runs)"
         << " | Length=" << len_a << " | AvgRisk=" << risk_a << "\n";
    gm_updated.savePathCSV("results/path_adaptive.csv", path_adaptive);

    // Save metrics
    ofstream mf("results/metrics.txt");
    mf << fixed << setprecision(4);
    mf << "A*:     Length=" << len_astar << ", AvgRisk=" << risk_astar << ", Time(µs)=" << time_astar_us << "\n";
    mf << "RiskA*: Length=" << len_riska << ", AvgRisk=" << risk_riska << ", Time(µs)=" << time_riska_us << "\n";
    mf << "Adaptive: Length=" << len_a << ", AvgRisk=" << risk_a << ", Time(µs)=" << time_adapt_us << "\n";
    mf.close();

    cout << "Results saved under results/ (risk_map.csv, path_*.csv, metrics.txt)\n";
    return 0;
}
