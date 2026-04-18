# # Assignment 4: Clustering, Web Search, and PageRank

# %%
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import math
import operator
import random
import time


BASE_DIR = Path.cwd()
Q1_DATA = BASE_DIR / "data" / "Q1- UCI Spam clustering" / "spambase.data"
WEBPAGES_DIR = BASE_DIR / "data" / "Q2- webSearch" / "webpages"
ACTIONS_FILE = BASE_DIR / "data" / "Q2- webSearch" / "actions.txt"
ANSWERS_FILE = BASE_DIR / "data" / "Q2- webSearch" / "answers.txt"
Q3_DIR = BASE_DIR / "data" / "Q3- PageRank"
SMALL_GRAPH = Q3_DIR / "small.txt"
WHOLE_GRAPH = Q3_DIR / "whole.txt"

DROP_LAST_LABEL = True

try:
    from pyspark.mllib.linalg import Vectors as SparkVectors
except ModuleNotFoundError:
    SparkVectors = None


# ## Part 1: Clustering
#
# Required functions:
#
# - `readVectorsSeq(filename)`
# - `kcenter(P, k)`
# - `kmeansPP(P, k)`
# - `kmeansObj(P, C)`

# %%
Vector = object


def readVectorsSeq(filename: str | Path, drop_last_label: bool = DROP_LAST_LABEL) -> list[Vector]:
    """Read comma-separated vectors from a file."""
    vectors: list[Vector] = []
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            values = [float(x) for x in line.split(",")]
            if drop_last_label:
                values = values[:-1]
            if SparkVectors is not None:
                vectors.append(SparkVectors.dense(values))
            else:
                vectors.append(values)
    return vectors


def sqdist(a: Vector, b: Vector) -> float:
    """Squared Euclidean distance."""
    return sum((x - y) * (x - y) for x, y in zip(a, b))


def kcenter(P: list[Vector], k: int) -> list[Vector]:
    """Farthest-first traversal for k-center clustering.

    The first center is the first point in P. Each later center is the point
    whose distance from its nearest existing center is maximum.
    Runtime is O(|P| * k) distance evaluations.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if not P:
        raise ValueError("P must not be empty")
    if k > len(P):
        raise ValueError("k cannot exceed the number of points")

    centers = [P[0]]
    min_distances = [sqdist(p, centers[0]) for p in P]

    for _ in range(1, k):
        farthest_index = max(range(len(P)), key=min_distances.__getitem__)
        new_center = P[farthest_index]
        centers.append(new_center)

        for i, point in enumerate(P):
            distance = sqdist(point, new_center)
            if distance < min_distances[i]:
                min_distances[i] = distance

    return centers


def kmeansPP(P: list[Vector], k: int, seed: int = 7) -> list[Vector]:
    """Choose k initial centers using the k-means++ sampling rule.

    The probability of choosing a point is proportional to its squared distance
    from the nearest current center.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if not P:
        raise ValueError("P must not be empty")
    if k > len(P):
        raise ValueError("k cannot exceed the number of points")

    rng = random.Random(seed)
    centers = [P[rng.randrange(len(P))]]
    min_distances = [sqdist(p, centers[0]) for p in P]

    for _ in range(1, k):
        total = sum(min_distances)
        if total == 0:
            centers.append(P[rng.randrange(len(P))])
            continue

        threshold = rng.random() * total
        cumulative = 0.0
        chosen_index = len(P) - 1
        for i, distance in enumerate(min_distances):
            cumulative += distance
            if cumulative >= threshold:
                chosen_index = i
                break

        new_center = P[chosen_index]
        centers.append(new_center)

        for i, point in enumerate(P):
            distance = sqdist(point, new_center)
            if distance < min_distances[i]:
                min_distances[i] = distance

    return centers


def kmeansObj(P: list[Vector], C: list[Vector]) -> float:
    """Average squared distance from each point to its nearest center."""
    if not P:
        raise ValueError("P must not be empty")
    if not C:
        raise ValueError("C must not be empty")
    return sum(min(sqdist(point, center) for center in C) for point in P) / len(P)


def run_clustering_experiment(k: int = 10, k1: int = 100) -> dict[str, float]:
    P = readVectorsSeq(Q1_DATA)
    print(f"Loaded {len(P)} points with {len(P[0])} dimensions")

    start = time.perf_counter()
    centers_kcenter = kcenter(P, k)
    kcenter_seconds = time.perf_counter() - start
    print(f"kcenter(P, {k}) running time: {kcenter_seconds:.4f} seconds")

    centers_pp = kmeansPP(P, k)
    pp_objective = kmeansObj(P, centers_pp)
    print(f"kmeansObj(P, kmeansPP(P, {k})): {pp_objective:.6f}")

    centers_k1 = kcenter(P, k1)
    coreset_centers = kmeansPP(centers_k1, k)
    coreset_objective = kmeansObj(P, coreset_centers)
    print(f"kmeansObj(P, kmeansPP(kcenter(P, {k1}), {k})): {coreset_objective:.6f}")

    return {
        "kcenter_seconds": kcenter_seconds,
        "kmeanspp_objective": pp_objective,
        "coreset_objective": coreset_objective,
    }



# ## Part 2: Web Search

# %%
CONNECTOR_WORDS = {
    "a",
    "an",
    "the",
    "they",
    "these",
    "this",
    "for",
    "is",
    "are",
    "was",
    "of",
    "or",
    "and",
    "does",
    "will",
    "whose",
}

PUNCTUATION = "{}[]<>=().,;'\"?#!-:"
PUNCTUATION_TABLE = str.maketrans({ch: " " for ch in PUNCTUATION})

SINGULAR_FORMS = {
    "stacks": "stack",
    "structures": "structure",
    "applications": "application",
}


def normalize_word(word: str) -> str:
    word = word.lower()
    return SINGULAR_FORMS.get(word, word)


class MySet:
    def __init__(self, elements=None):
        self.elements = []
        if elements:
            for element in elements:
                self.addElement(element)

    def addElement(self, element):
        if element not in self.elements:
            self.elements.append(element)

    def union(self, otherSet: "MySet") -> "MySet":
        result = MySet(self.elements)
        for element in otherSet.elements:
            result.addElement(element)
        return result

    def intersection(self, otherSet: "MySet") -> "MySet":
        return MySet([element for element in self.elements if element in otherSet.elements])

    def __iter__(self):
        return iter(self.elements)

    def __len__(self):
        return len(self.elements)

    def __repr__(self):
        return f"MySet({self.elements!r})"


class Position:
    def __init__(self, p: "PageEntry", wordIndex: int):
        self.p = p
        self.wordIndex = wordIndex

    def getPageEntry(self) -> "PageEntry":
        return self.p

    def getWordIndex(self) -> int:
        return self.wordIndex

    def __repr__(self):
        return f"Position({self.p.pageName!r}, {self.wordIndex})"


class WordEntry:
    def __init__(self, word: str):
        self.word = normalize_word(word)
        self.positions: list[Position] = []

    def addPosition(self, position: Position):
        self.positions.append(position)

    def addPositions(self, positions: list[Position]):
        for position in positions:
            self.addPosition(position)

    def getAllPositionsForThisWord(self) -> list[Position]:
        return self.positions

    def __repr__(self):
        return f"WordEntry({self.word!r}, positions={len(self.positions)})"


class PageIndex:
    def __init__(self, page: "PageEntry"):
        self.page = page
        self.word_entries: dict[str, WordEntry] = {}

    def addPositionForWord(self, str_: str, p: Position):
        word = normalize_word(str_)
        if word not in self.word_entries:
            self.word_entries[word] = WordEntry(word)
        self.word_entries[word].addPosition(p)

    def getWordEntries(self) -> list[WordEntry]:
        return list(self.word_entries.values())

    def getTermFrequency(self, word: str) -> float:
        word = normalize_word(word)
        if self.page.total_words == 0:
            return 0.0
        entry = self.word_entries.get(word)
        if entry is None:
            return 0.0
        return len(entry.getAllPositionsForThisWord()) / self.page.total_words


class PageEntry:
    WEBPAGES_DIR = WEBPAGES_DIR

    def __init__(self, pageName: str):
        self.pageName = pageName
        self.pageIndex = PageIndex(self)
        self.total_words = 0
        self._read_page()

    def _read_page(self):
        path = self.WEBPAGES_DIR / self.pageName
        text = path.read_text(encoding="utf-8")
        text = text.translate(PUNCTUATION_TABLE)

        for word_index, raw_word in enumerate(text.split(), start=1):
            self.total_words += 1
            word = normalize_word(raw_word)
            if word in CONNECTOR_WORDS:
                continue
            self.pageIndex.addPositionForWord(word, Position(self, word_index))

    def getPageIndex(self) -> PageIndex:
        return self.pageIndex

    def __repr__(self):
        return f"PageEntry({self.pageName!r})"


class MyHashTable:
    def __init__(self, bucket_count: int = 211):
        self.bucket_count = bucket_count
        self.table: dict[str, WordEntry] = {}

    def getHashIndex(self, str_: str) -> int:
        value = 0
        for char in normalize_word(str_):
            value = (value * 31 + ord(char)) % self.bucket_count
        return value

    def addPositionsForWord(self, w: WordEntry):
        word = normalize_word(w.word)
        if word not in self.table:
            self.table[word] = WordEntry(word)
        self.table[word].addPositions(w.getAllPositionsForThisWord())

    def get(self, word: str) -> WordEntry | None:
        return self.table.get(normalize_word(word))


class InvertedPageIndex:
    def __init__(self):
        self.pages: dict[str, PageEntry] = {}
        self.index = MyHashTable()

    def addPage(self, p: PageEntry):
        if p.pageName in self.pages:
            return
        self.pages[p.pageName] = p
        for word_entry in p.getPageIndex().getWordEntries():
            self.index.addPositionsForWord(word_entry)

    def getPagesWhichContainWord(self, str_: str) -> MySet:
        entry = self.index.get(str_)
        result = MySet()
        if entry is None:
            return result
        for position in entry.getAllPositionsForThisWord():
            result.addElement(position.getPageEntry())
        return result

    def getPage(self, page_name: str) -> PageEntry | None:
        return self.pages.get(page_name)


class SearchEngine:
    def __init__(self):
        self.invertedPageIndex = InvertedPageIndex()

    def performAction(self, actionMessage: str) -> str | None:
        parts = actionMessage.strip().split()
        if not parts:
            return None

        action = parts[0]

        if action == "addPage":
            page_name = parts[1]
            self.invertedPageIndex.addPage(PageEntry(page_name))
            return None

        if action == "queryFindPagesWhichContainWord":
            word = parts[1]
            pages = self.invertedPageIndex.getPagesWhichContainWord(word)
            if len(pages) == 0:
                return f"No webpage contains word {word.lower()}"
            names = sorted(page.pageName for page in pages)
            return ", ".join(names)

        if action == "queryFindPositionsOfWordInAPage":
            word = parts[1]
            page_name = parts[2]
            page = self.invertedPageIndex.getPage(page_name)
            if page is None:
                return f"No webpage {page_name} found"

            entry = page.getPageIndex().word_entries.get(normalize_word(word))
            if entry is None:
                return f"Webpage {page_name} does not contain word {word.lower()}"

            positions = sorted(position.getWordIndex() for position in entry.getAllPositionsForThisWord())
            return ", ".join(str(position) for position in positions)

        raise ValueError(f"Unknown action: {actionMessage}")


def run_search_actions(actions_file: str | Path = ACTIONS_FILE) -> list[str]:
    search_engine = SearchEngine()
    outputs: list[str] = []
    with open(actions_file, "r", encoding="utf-8") as f:
        for action in f:
            action = action.strip()
            if not action:
                continue
            output = search_engine.performAction(action)
            if output is not None:
                outputs.append(output)
                print(output)
    return outputs



# ## Part 3: PageRank
#
# The graph files are stored under `data/Q3- PageRank/`.
# The downloaded `small.txt` has node IDs 1..100. Its highest PageRank score
# should be about 0.036, which matches the assignment sanity check.

# %%
def read_edges_seq(filename: str | Path) -> set[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            source, destination = int(parts[0]), int(parts[1])
            edges.add((source, destination))
    return edges


def contiguous_nodes(edges: set[tuple[int, int]], n: int | None = None) -> list[int]:
    if not edges and n is None:
        raise ValueError("Need edges or n to determine nodes")

    if edges:
        min_id = min(min(source, destination) for source, destination in edges)
    else:
        min_id = 1

    if n is None:
        nodes = sorted({node for edge in edges for node in edge})
    elif min_id == 0:
        nodes = list(range(n))
    else:
        nodes = list(range(1, n + 1))

    return nodes


def pagerank_seq(
    edges: set[tuple[int, int]],
    n: int | None = None,
    beta: float = 0.8,
    iterations: int = 40,
) -> dict[int, float]:
    """Pure-Python PageRank for checking small graphs."""
    nodes = contiguous_nodes(edges, n)
    node_count = len(nodes)
    outlinks: dict[int, set[int]] = {node: set() for node in nodes}

    for source, destination in edges:
        outlinks.setdefault(source, set()).add(destination)
        outlinks.setdefault(destination, set())

    ranks = {node: 1.0 / node_count for node in nodes}
    teleport = (1.0 - beta) / node_count

    for _ in range(iterations):
        new_ranks = {node: teleport for node in nodes}
        for source, destinations in outlinks.items():
            if not destinations:
                continue
            contribution = beta * ranks[source] / len(destinations)
            for destination in destinations:
                new_ranks[destination] += contribution
        ranks = new_ranks

    return ranks


def top_bottom_pages(ranks: dict[int, float], count: int = 5) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    top = sorted(ranks.items(), key=lambda item: (-item[1], item[0]))[:count]
    bottom = sorted(ranks.items(), key=lambda item: (item[1], item[0]))[:count]
    return top, bottom


def run_pagerank_file(filename: str | Path, n: int, beta: float = 0.8, iterations: int = 40):
    edges = read_edges_seq(filename)
    ranks = pagerank_seq(edges, n=n, beta=beta, iterations=iterations)
    top, bottom = top_bottom_pages(ranks)
    print("Top 5 nodes:", top)
    print("Bottom 5 nodes:", bottom)
    print("Highest score:", top[0][1])
    return ranks



# ### Spark PageRank Version
#
# Use this in an environment where `pyspark` is installed.

# %%
def pagerank_spark(sc, filename: str | Path, n: int, first_node_id: int = 1, beta: float = 0.8, iterations: int = 40):
    """RDD-based PageRank implementation for Spark.

    `first_node_id` should be 1 for node IDs 1..n, and 0 for node IDs 0..n-1.
    """
    nodes = sc.parallelize(range(first_node_id, first_node_id + n))

    def parse_edge(line: str) -> tuple[int, int]:
        source, destination = line.strip().split()[:2]
        return int(source), int(destination)

    edges = sc.textFile(str(filename)).map(parse_edge).distinct().cache()
    outlinks = edges.groupByKey().mapValues(lambda values: sorted(set(values))).cache()
    ranks = nodes.map(lambda node: (node, 1.0 / n))
    zero_contribs = nodes.map(lambda node: (node, 0.0))
    teleport = (1.0 - beta) / n

    for _ in range(iterations):
        contributions = outlinks.join(ranks).flatMap(
            lambda item: [
                (destination, item[1][1] / len(item[1][0]))
                for destination in item[1][0]
            ]
        )
        summed = zero_contribs.union(contributions).reduceByKey(operator.add)
        ranks = summed.mapValues(lambda rank_sum: teleport + beta * rank_sum)

    return ranks


def report_spark_pagerank(sc, filename: str | Path, n: int, first_node_id: int = 1):
    ranks = pagerank_spark(sc, filename, n=n, first_node_id=first_node_id)
    top = ranks.takeOrdered(5, key=lambda item: (-item[1], item[0]))
    bottom = ranks.takeOrdered(5, key=lambda item: (item[1], item[0]))
    print("Top 5 nodes:", top)
    print("Bottom 5 nodes:", bottom)
    return top, bottom


# %%
# Spark usage example:
# from pyspark import SparkContext
# sc = SparkContext.getOrCreate()
# report_spark_pagerank(sc, SMALL_GRAPH, n=100)
# report_spark_pagerank(sc, WHOLE_GRAPH, n=1000)


def main():
    # Change k and k1 here if your report uses different values.
    if Q1_DATA.exists():
        run_clustering_experiment(k=10, k1=100)
    else:
        print(f"Missing dataset: {Q1_DATA}")

    if ACTIONS_FILE.exists():
        search_outputs = run_search_actions(ACTIONS_FILE)
        if ANSWERS_FILE.exists():
            expected_outputs = ANSWERS_FILE.read_text(encoding="utf-8").splitlines()
            print("Matches answers.txt:", search_outputs == expected_outputs)
    else:
        print(f"Missing actions file: {ACTIONS_FILE}")

    if SMALL_GRAPH.exists():
        print("small.txt PageRank")
        run_pagerank_file(SMALL_GRAPH, n=100)
    else:
        print(f"Missing graph file: {SMALL_GRAPH}")

    if WHOLE_GRAPH.exists():
        print("whole.txt PageRank")
        run_pagerank_file(WHOLE_GRAPH, n=1000)
    else:
        print(f"Missing graph file: {WHOLE_GRAPH}")


if __name__ == "__main__":
    main()
