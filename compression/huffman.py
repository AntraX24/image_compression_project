import heapq
from collections import defaultdict
import numpy as np

class Node:
    def __init__(self, symbol, freq):
        self.symbol = symbol
        self.freq = freq
        self.left = None
        self.right = None

    def __lt__(self, other):
        return self.freq < other.freq

def build_tree(freq_map):
    heap = [Node(k, v) for k, v in freq_map.items()]
    heapq.heapify(heap)
    while len(heap) > 1:
        n1 = heapq.heappop(heap)
        n2 = heapq.heappop(heap)
        merged = Node(None, n1.freq + n2.freq)
        merged.left, merged.right = n1, n2
        heapq.heappush(heap, merged)
    return heap[0]

def build_code_table(node, prefix="", code_map={}):
    if node:
        if node.symbol is not None:
            code_map[node.symbol] = prefix
        build_code_table(node.left, prefix + "0", code_map)
        build_code_table(node.right, prefix + "1", code_map)
    return code_map

def huffman_encode(img_array):
    flat = img_array.flatten()
    freq = defaultdict(int)
    for val in flat:
        freq[val] += 1
    tree = build_tree(freq)
    code_map = build_code_table(tree)
    encoded = ''.join([code_map[p] for p in flat])
    return encoded, tree, img_array.shape

def huffman_decode(encoded, tree, shape):
    decoded = []
    node = tree
    for bit in encoded:
        node = node.left if bit == '0' else node.right
        if node.symbol is not None:
            decoded.append(node.symbol)
            node = tree
    return np.array(decoded, dtype=np.uint8).reshape(shape)
