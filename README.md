# Assignment 4: Clustering, Web Search, and PageRank

This repository contains the solution for CSL7110 Assignment 4.

## Files

- `assignment4_solution.py`: main runnable Python solution.
- `Assignment4_Solution.ipynb`: notebook version of the solution.
- `data/Q1- UCI Spam clustering/spambase.data`: clustering dataset.
- `data/Q2- webSearch/`: web-search pages, actions, and expected answers.
- `data/Q3- PageRank/small.txt`: small PageRank graph.
- `data/Q3- PageRank/whole.txt`: full PageRank graph.

## Setup

From the assignment folder:

```bash
cd /Users/nupurgupta/Documents/iit/ml_with_bigdata/assignment4
```

Optional, if using a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

For the Spark PageRank run, install PySpark:

```bash
python3 -m pip install pyspark
```

If Spark gives a Java error on macOS, install and configure Java:

```bash
brew install openjdk@17
export JAVA_HOME=$(/usr/libexec/java_home -v 17)
java -version
```

## Run Everything

```bash
python3 assignment4_solution.py
```

This runs:

- Part 1 clustering
- Part 2 web-search actions
- Part 3 pure-Python PageRank on `small.txt` and `whole.txt`

## Run Parts Separately

### Part 1: Clustering

```bash
python3 -c "from assignment4_solution import run_clustering_experiment; run_clustering_experiment(k=10, k1=100)"
```

### Part 2: Web Search

```bash
python3 -c "from assignment4_solution import run_search_actions, ACTIONS_FILE, ANSWERS_FILE; out = run_search_actions(ACTIONS_FILE); print('Matches answers.txt:', out == ANSWERS_FILE.read_text(encoding='utf-8').splitlines())"
```

### Part 3: PageRank Without Spark

```bash
python3 -c "from assignment4_solution import run_pagerank_file, SMALL_GRAPH, WHOLE_GRAPH; print('small.txt PageRank'); run_pagerank_file(SMALL_GRAPH, n=100); print('whole.txt PageRank'); run_pagerank_file(WHOLE_GRAPH, n=1000)"
```

### Part 3: PageRank With Spark

```bash
python3 - <<'PY'
from pyspark import SparkContext
from assignment4_solution import report_spark_pagerank, SMALL_GRAPH, WHOLE_GRAPH

sc = SparkContext.getOrCreate()

print("small.txt Spark PageRank")
report_spark_pagerank(sc, SMALL_GRAPH, n=100)

print("whole.txt Spark PageRank")
report_spark_pagerank(sc, WHOLE_GRAPH, n=1000)

sc.stop()
PY
```

## Expected Key Outputs

### Clustering

```text
Loaded 4601 points with 57 dimensions
kmeansObj(P, kmeansPP(P, 10)): 27185.467955
kmeansObj(P, kmeansPP(kcenter(P, 100), 10)): 182231.233491
```

The exact `kcenter(P, 10)` running time may vary by run.

### Web Search

```text
Matches answers.txt: True
```

### PageRank

For `small.txt`, the highest PageRank score is approximately:

```text
0.03573120223267159
```

For `whole.txt`, the top 5 nodes are:

```text
263, 537, 965, 243, 285
```

## Notes

- For clustering, the last column of `spambase.data` is treated as the label and dropped by default because clustering is unsupervised.
- Duplicate directed edges in PageRank are treated as one edge.
- The `small.txt` graph in the downloaded PageRank dataset uses node IDs `1..100`; therefore the code runs it with `n=100`.
