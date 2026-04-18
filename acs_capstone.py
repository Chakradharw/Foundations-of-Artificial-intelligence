"""
=============================================================================
FAI CAPSTONE PROJECT
Replication: "Arc Consistency during Search" (Likitvivatanavong et al., IJCAI 2007)

Author: Chakradhar Reddy Janupala
Course: CS5100 - Foundations of Artificial Intelligence, Spring 2026

=============================================================================
"""

import random
import time
import sys
import os
from collections import deque

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("WARNING: matplotlib not installed. Run: pip3 install matplotlib")
    print("Results will print but no plots generated.\n")



# PART 1: CSP GENERATOR 


def generate_random_csp(n, e, d, tightness):
    variables = list(range(n))
    domains = {v: list(range(d)) for v in variables}
    all_edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if e > len(all_edges):
        e = len(all_edges)
    selected = random.sample(all_edges, e)

    constraints = {}
    neighbors = {v: set() for v in variables}

    for (x, y) in selected:
        allowed = set()
        for a in range(d):
            for b in range(d):
                if random.random() >= tightness:
                    allowed.add((a, b))
        if not allowed:
            allowed.add((random.randint(0, d - 1), random.randint(0, d - 1)))
        constraints[(x, y)] = allowed
        constraints[(y, x)] = {(b, a) for (a, b) in allowed}
        neighbors[x].add(y)
        neighbors[y].add(x)

    return variables, domains, constraints, neighbors


# 
# PART 2: RLFAP PARSER
#

def parse_rlfap(var_file, dom_file, ctr_file):
    """
    Parse RLFAP CELAR instance files into our CSP format.

    var.txt: each line = "var_number  domain_number"
    dom.txt: each line = "domain_number  cardinality  val1 val2 val3 ..."
    ctr.txt: each line = "var1  var2  type  operator  deviation"
             constraint means: |value(var1) - value(var2)| operator deviation

    Returns: variables, domains, constraints, neighbors
    """
    domain_defs = {}
    with open(dom_file, 'r') as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            dom_id = int(parts[0])
            cardinality = int(parts[1])
            values = [int(x) for x in parts[2:2 + cardinality]]
            domain_defs[dom_id] = values

    variables = []
    domains = {}
    var_domain_map = {}
    with open(var_file, 'r') as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            var_id = int(parts[0])
            dom_id = int(parts[1])
            variables.append(var_id)
            domains[var_id] = list(domain_defs[dom_id])
            var_domain_map[var_id] = dom_id

    constraints = {}
    neighbors = {v: set() for v in variables}
    var_set = set(variables)

    with open(ctr_file, 'r') as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            v1 = int(parts[0])
            v2 = int(parts[1])
            operator = parts[3]
            deviation = int(parts[4])

            if v1 not in var_set or v2 not in var_set:
                continue

            allowed = set()
            for a in domains[v1]:
                for b in domains[v2]:
                    diff = abs(a - b)
                    if operator == '=' and diff == deviation:
                        allowed.add((a, b))
                    elif operator == '>' and diff > deviation:
                        allowed.add((a, b))

            if (v1, v2) in constraints:
                constraints[(v1, v2)] &= allowed
                constraints[(v2, v1)] &= {(b, a) for (a, b) in constraints[(v1, v2)]}
            else:
                constraints[(v1, v2)] = allowed
                constraints[(v2, v1)] = {(b, a) for (a, b) in allowed}
                neighbors[v1].add(v2)
                neighbors[v2].add(v1)

    num_vars = len(variables)
    num_cons = sum(1 for (x, y) in constraints if x < y)
    max_dom = max(len(d) for d in domains.values())
    min_dom = min(len(d) for d in domains.values())

    print(f"  RLFAP loaded: {num_vars} variables, {num_cons} constraints")
    print(f"  Domain sizes: {min_dom} to {max_dom}")

    return variables, domains, constraints, neighbors


# 
# PART 3: ACS-3 (Baseline)
# 

class ACS3:
    def __init__(self):
        self.cc = 0
        self.nodes = 0

    def init(self, variables, domains, constraints, neighbors):
        self.vars = variables
        self.dom = {v: list(d) for v, d in domains.items()}
        self.dom_set = {v: set(d) for v, d in domains.items()}
        self.con = constraints
        self.nbrs = neighbors
        self.stack = []
        self.cc = 0
        self.nodes = 0
        queue = deque((x, y) for (x, y) in constraints)
        return self._propagate(queue)

    def _has_support(self, x, a, y):
        for b in self.dom[y]:
            self.cc += 1
            if (a, b) in self.con[(x, y)]:
                return True
        return False

    def _revise(self, x, y):
        to_remove = []
        for a in self.dom[x]:
            if not self._has_support(x, a, y):
                to_remove.append(a)
        if to_remove:
            rm = set(to_remove)
            self.dom[x] = [v for v in self.dom[x] if v not in rm]
            self.dom_set[x] -= rm
            return True
        return False

    def _propagate(self, queue):
        while queue:
            (x, y) = queue.popleft()
            if self._revise(x, y):
                if not self.dom[x]:
                    return False
                for w in self.nbrs[x]:
                    if w != y:
                        queue.append((w, x))
        return True

    def try_assign(self, x, a):
        self.nodes += 1
        saved_dom = {v: list(d) for v, d in self.dom.items()}
        saved_set = {v: set(d) for v, d in self.dom_set.items()}
        self.stack.append((saved_dom, saved_set))
        self.dom[x] = [a]
        self.dom_set[x] = {a}
        queue = deque((y, x) for y in self.nbrs[x])
        if self._propagate(queue):
            return True
        saved_dom, saved_set = self.stack.pop()
        self.dom = saved_dom
        self.dom_set = saved_set
        return False

    def backjump(self):
        if self.stack:
            saved_dom, saved_set = self.stack.pop()
            self.dom = saved_dom
            self.dom_set = saved_set


# 
# PART 4: ACS-3.1record
# 

class ACS31Record:
    def __init__(self):
        self.cc = 0
        self.nodes = 0

    def init(self, variables, domains, constraints, neighbors):
        self.vars = variables
        self.dom = {v: list(d) for v, d in domains.items()}
        self.dom_set = {v: set(d) for v, d in domains.items()}
        self.con = constraints
        self.nbrs = neighbors
        self.stack = []
        self.cc = 0
        self.nodes = 0
        self.last = {}
        for (x, y) in constraints:
            for a in domains[x]:
                self.last[(x, a, y)] = None
        queue = deque((x, y) for (x, y) in constraints)
        return self._propagate(queue)

    def _has_support(self, x, a, y):
        lv = self.last.get((x, a, y))
        if lv is not None and lv in self.dom_set[y]:
            self.cc += 1
            if (a, lv) in self.con[(x, y)]:
                return True
        for b in self.dom[y]:
            self.cc += 1
            if (a, b) in self.con[(x, y)]:
                self.last[(x, a, y)] = b
                return True
        return False

    def _revise(self, x, y):
        to_remove = []
        for a in self.dom[x]:
            if not self._has_support(x, a, y):
                to_remove.append(a)
        if to_remove:
            rm = set(to_remove)
            self.dom[x] = [v for v in self.dom[x] if v not in rm]
            self.dom_set[x] -= rm
            return True
        return False

    def _propagate(self, queue):
        while queue:
            (x, y) = queue.popleft()
            if self._revise(x, y):
                if not self.dom[x]:
                    return False
                for w in self.nbrs[x]:
                    if w != y:
                        queue.append((w, x))
        return True

    def try_assign(self, x, a):
        self.nodes += 1
        saved_dom = {v: list(d) for v, d in self.dom.items()}
        saved_set = {v: set(d) for v, d in self.dom_set.items()}
        saved_last = dict(self.last)
        self.stack.append((saved_dom, saved_set, saved_last))
        self.dom[x] = [a]
        self.dom_set[x] = {a}
        queue = deque((y, x) for y in self.nbrs[x])
        if self._propagate(queue):
            return True
        saved_dom, saved_set, saved_last = self.stack.pop()
        self.dom = saved_dom
        self.dom_set = saved_set
        self.last = saved_last
        return False

    def backjump(self):
        if self.stack:
            s = self.stack.pop()
            self.dom = s[0]
            self.dom_set = s[1]
            self.last = s[2]


# 
# PART 5: ACS-residue
# 

class ACSResidue:
    def __init__(self):
        self.cc = 0
        self.nodes = 0

    def init(self, variables, domains, constraints, neighbors):
        self.vars = variables
        self.dom = {v: list(d) for v, d in domains.items()}
        self.dom_set = {v: set(d) for v, d in domains.items()}
        self.con = constraints
        self.nbrs = neighbors
        self.stack = []
        self.cc = 0
        self.nodes = 0
        self.last = {}
        for (x, y) in constraints:
            for a in domains[x]:
                self.last[(x, a, y)] = None
        queue = deque((x, y) for (x, y) in constraints)
        return self._propagate(queue)

    def _has_support(self, x, a, y):
        lv = self.last.get((x, a, y))
        if lv is not None and lv in self.dom_set[y]:
            self.cc += 1
            if (a, lv) in self.con[(x, y)]:
                return True
        for b in self.dom[y]:
            self.cc += 1
            if (a, b) in self.con[(x, y)]:
                self.last[(x, a, y)] = b
                return True
        return False

    def _revise(self, x, y):
        to_remove = []
        for a in self.dom[x]:
            if not self._has_support(x, a, y):
                to_remove.append(a)
        if to_remove:
            rm = set(to_remove)
            self.dom[x] = [v for v in self.dom[x] if v not in rm]
            self.dom_set[x] -= rm
            return True
        return False

    def _propagate(self, queue):
        while queue:
            (x, y) = queue.popleft()
            if self._revise(x, y):
                if not self.dom[x]:
                    return False
                for w in self.nbrs[x]:
                    if w != y:
                        queue.append((w, x))
        return True

    def try_assign(self, x, a):
        self.nodes += 1
        saved_dom = {v: list(d) for v, d in self.dom.items()}
        saved_set = {v: set(d) for v, d in self.dom_set.items()}
        self.stack.append((saved_dom, saved_set))
        self.dom[x] = [a]
        self.dom_set[x] = {a}
        queue = deque((y, x) for y in self.nbrs[x])
        if self._propagate(queue):
            return True
        saved_dom, saved_set = self.stack.pop()
        self.dom = saved_dom
        self.dom_set = saved_set
        return False

    def backjump(self):
        if self.stack:
            saved_dom, saved_set = self.stack.pop()
            self.dom = saved_dom
            self.dom_set = saved_set


# 
# PART 6: MAC SEARCH
# 

def mac_search(acs, variables, domains, constraints, neighbors, timeout=300):
    start = time.time()
    if not acs.init(variables, domains, constraints, neighbors):
        return False, acs.cc, time.time() - start, acs.nodes

    free = set(variables)

    def search():
        if time.time() - start > timeout:
            return None
        if not free:
            return True

        best, best_score = None, float('inf')
        for v in free:
            dom_size = len(acs.dom[v])
            if dom_size == 0:
                return False
            score = dom_size / max(len(acs.nbrs[v]), 1)
            if score < best_score:
                best_score = score
                best = v
        x = best

        for a in sorted(acs.dom[x]):
            if time.time() - start > timeout:
                return None
            if acs.try_assign(x, a):
                free.discard(x)
                result = search()
                if result is True:
                    return True
                if result is None:
                    return None
                free.add(x)
                acs.backjump()
        return False

    sys.setrecursionlimit(10000)
    result = search()
    return result, acs.cc, time.time() - start, acs.nodes


# 
# PART 7: PHASE TRANSITION CALIBRATION
# 

def calibrate_tightness(n, e, d, samples=10, timeout=15):
    lo, hi = 0.2, 0.95
    for _ in range(10):
        mid = (lo + hi) / 2
        sat = 0
        for i in range(samples):
            random.seed(77777 + d * 100 + i)
            vs, doms, cons, nbrs = generate_random_csp(n, e, d, mid)
            acs = ACS3()
            r, _, _, _ = mac_search(acs, vs, doms, cons, nbrs, timeout=timeout)
            if r is True:
                sat += 1
        if sat / samples > 0.5:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2, 3)


# 
# PART 8: EXPERIMENTS
# 

ALGORITHMS = [
    ('ACS-3', ACS3),
    ('ACS-3.1record', ACS31Record),
    ('ACS-residue', ACSResidue),
]

STYLES = {
    'ACS-3':          {'color': '#d62728', 'marker': 's', 'ls': '-'},
    'ACS-3.1record':  {'color': '#1f77b4', 'marker': 'o', 'ls': '--'},
    'ACS-residue':    {'color': '#2ca02c', 'marker': '^', 'ls': '-'},
}


def experiment_random_csp():
    """Experiment 1: Random binary CSPs, varying domain size."""
    print("=" * 70)
    print("EXPERIMENT 1: Random Binary CSPs (varying domain size)")
    print("=" * 70)

    n, e = 50, 125
    num_inst = 10
    timeout = 60
    domain_sizes = [5, 10, 15, 20, 25, 30]

    print("\nCalibrating tightness...")
    tight = {}
    for d in domain_sizes:
        t = calibrate_tightness(n, e, d)
        tight[d] = t
        print(f"  d={d}: tightness={t}")

    results = {name: {'checks': [], 'times': [], 'nodes': []}
               for name, _ in ALGORITHMS}

    for d in domain_sizes:
        print(f"\nRunning d={d}...")
        d_checks = {name: [] for name, _ in ALGORITHMS}
        d_times  = {name: [] for name, _ in ALGORITHMS}
        d_nodes  = {name: [] for name, _ in ALGORITHMS}

        for inst in range(num_inst):
            seed = d * 10000 + inst * 17 + 3
            for alg_name, AlgClass in ALGORITHMS:
                random.seed(seed)
                vs, doms, cons, nbrs = generate_random_csp(n, e, d, tight[d])
                acs = AlgClass()
                r, cc, t, nd = mac_search(acs, vs, doms, cons, nbrs, timeout=timeout)
                d_checks[alg_name].append(cc)
                d_times[alg_name].append(t)
                d_nodes[alg_name].append(nd)

        for name, _ in ALGORITHMS:
            avg_c = sum(d_checks[name]) / num_inst
            tot_t = sum(d_times[name])
            avg_n = sum(d_nodes[name]) / num_inst
            results[name]['checks'].append(avg_c)
            results[name]['times'].append(tot_t)
            results[name]['nodes'].append(avg_n)
            print(f"  {name:18s}: checks={avg_c:>12,.0f}  "
                  f"time={tot_t:>7.3f}s  nodes={avg_n:>8,.0f}")

    return domain_sizes, results


def experiment_rlfap(var_file, dom_file, ctr_file):
    """Experiment 2: RLFAP scen02 benchmark."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: RLFAP scen02 (Real-World Benchmark)")
    print("=" * 70)

    print("\nParsing RLFAP files...")
    variables, domains, constraints, neighbors = parse_rlfap(
        var_file, dom_file, ctr_file)

    timeout = 600
    repeat = 2

    results = {}
    for alg_name, AlgClass in ALGORITHMS:
        print(f"\nRunning {alg_name}...")
        total_time = 0
        total_cc = 0
        total_nodes = 0
        for _ in range(repeat):
            acs = AlgClass()
            result, cc, elapsed, nodes = mac_search(
                acs, variables, domains, constraints, neighbors, timeout=timeout)
            total_time += elapsed
            total_cc = cc        # constraint checks are deterministic, same every run
            total_nodes = nodes
        elapsed = total_time
        cc = total_cc
        nodes = total_nodes

        status = "SOLVED" if result is True else ("TIMEOUT" if result is None else "UNSAT")
        results[alg_name] = {
            'status': status,
            'checks': cc,
            'time': elapsed,
            'nodes': nodes,
        }
        print(f"  Status: {status}")
        print(f"  Constraint checks: {cc:,}")
        print(f"  Runtime: {elapsed:.3f}s")
        print(f"  Nodes explored: {nodes:,}")

    return results


# 
# PART 9: PLOTTING AND SUMMARIES
# 

def plot_random_results(domain_sizes, results):
    if not HAS_MATPLOTLIB:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for name, s in STYLES.items():
        ax1.plot(domain_sizes, results[name]['checks'],
                 color=s['color'], marker=s['marker'], ls=s['ls'],
                 lw=2, ms=7, label=name)
    ax1.set_xlabel('Domain Size', fontsize=11)
    ax1.set_ylabel('Avg Constraint Checks', fontsize=11)
    ax1.set_title('Constraint Checks', fontsize=12)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

    for name, s in STYLES.items():
        ax2.plot(domain_sizes, results[name]['times'],
                 color=s['color'], marker=s['marker'], ls=s['ls'],
                 lw=2, ms=7, label=name)
    ax2.set_xlabel('Domain Size', fontsize=11)
    ax2.set_ylabel('Total Time (seconds)', fontsize=11)
    ax2.set_title('Runtime', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    fig.suptitle('Experiment 1: Random Binary CSPs at Phase Transition (n=50, e=125)',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig('experiment1_random_csp.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nPlot saved: experiment1_random_csp.png")


def plot_rlfap_results(results):
    if not HAS_MATPLOTLIB:
        return
    names = list(results.keys())
    checks = [results[n]['checks'] for n in names]
    times = [results[n]['time'] for n in names]
    colors = [STYLES[n]['color'] for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    bars1 = ax1.bar(names, checks, color=colors, edgecolor='black', linewidth=0.5)
    ax1.set_ylabel('Constraint Checks', fontsize=11)
    ax1.set_title('Constraint Checks', fontsize=12)
    ax1.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))
    for bar, val in zip(bars1, checks):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f'{val:,.0f}', ha='center', va='bottom', fontsize=9)

    bars2 = ax2.bar(names, times, color=colors, edgecolor='black', linewidth=0.5)
    ax2.set_ylabel('Runtime (seconds)', fontsize=11)
    ax2.set_title('Runtime', fontsize=12)
    for bar, val in zip(bars2, times):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f'{val:.2f}s', ha='center', va='bottom', fontsize=9)

    fig.suptitle('Experiment 2: RLFAP scen02 (200 variables, 1235 constraints)',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig('experiment2_rlfap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nPlot saved: experiment2_rlfap.png")


def print_random_summary(domain_sizes, results):
    print("\n" + "=" * 85)
    print("SUMMARY: Random CSP Results")
    print("=" * 85)
    print(f"{'d':>6} | {'ACS-3':>14} | {'3.1record':>14} | {'Residue':>14} | "
          f"{'Savings':>8} | {'Nodes OK':>9}")
    print("-" * 80)
    for i, d in enumerate(domain_sizes):
        c3 = results['ACS-3']['checks'][i]
        cres = results['ACS-residue']['checks'][i]
        saving = (1 - cres / c3) * 100 if c3 > 0 else 0
        n3 = results['ACS-3']['nodes'][i]
        nrec = results['ACS-3.1record']['nodes'][i]
        nres = results['ACS-residue']['nodes'][i]
        match = "YES" if n3 == nrec == nres else "no"
        print(f"{d:>6} | {c3:>14,.0f} | "
              f"{results['ACS-3.1record']['checks'][i]:>14,.0f} | "
              f"{cres:>14,.0f} | {saving:>7.1f}% | {match:>9}")


def print_rlfap_summary(results):
    print("\n" + "=" * 70)
    print("SUMMARY: RLFAP scen02 Results")
    print("=" * 70)
    print(f"{'Algorithm':>18} | {'Status':>8} | {'Checks':>14} | "
          f"{'Time':>10} | {'Nodes':>10}")
    print("-" * 70)
    for name in results:
        r = results[name]
        print(f"{name:>18} | {r['status']:>8} | {r['checks']:>14,} | "
              f"{r['time']:>9.3f}s | {r['nodes']:>10,}")


# 
# PART 10: MAIN
# 

if __name__ == "__main__":
    print(f"Python {sys.version}")
    print("FAI Capstone: Arc Consistency during Search (IJCAI 2007)")
    print("=" * 70 + "\n")

    # --- Experiment 1: Random CSPs ---
    d_sizes, random_results = experiment_random_csp()
    print_random_summary(d_sizes, random_results)
    plot_random_results(d_sizes, random_results)

    # --- Experiment 2: RLFAP ---
    script_dir = os.path.dirname(os.path.abspath(__file__))
    var_file = os.path.join(script_dir, 'var.txt')
    dom_file = os.path.join(script_dir, 'dom.txt')
    ctr_file = os.path.join(script_dir, 'ctr.txt')

    if os.path.exists(var_file) and os.path.exists(dom_file) and os.path.exists(ctr_file):
        rlfap_results = experiment_rlfap(var_file, dom_file, ctr_file)
        print_rlfap_summary(rlfap_results)
        plot_rlfap_results(rlfap_results)
    else:
        print("\n" + "=" * 70)
        print("RLFAP FILES NOT FOUND")
        print("=" * 70)
        print("Place var.txt, dom.txt, ctr.txt (from RLFAP scen02)")
        print(f"in the same folder as this script: {script_dir}")
        print("Download from: https://miat.inrae.fr/schiex/Export/FullRLFAP.tgz")
        print("Then look inside CELAR/scen02/")

    print("\nDone.")
