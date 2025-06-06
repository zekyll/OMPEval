# OMPEval

Fast Texas Hold'em poker hand evaluation and equity calculation library, with both C++ and Python interfaces.

## Features

- **Fast hand evaluation**: ~700M evaluations/second (Python), ~775M evaluations/second (C++)
- **Equity calculation**: ~200M hands/second Monte Carlo simulation
- **Low memory usage**: ~200KB lookup tables
- **Multi-language**: Native C++ with Python bindings
- **Multi-threading**: Automatic parallel processing
- **Flexible ranges**: EquiLab-style hand range syntax

## Installation

### Python
```bash
pip install pybind11
python setup.py build_ext --inplace
pip install -e .
```

### C++
```bash
make              # Basic build
make SSE4=1       # With SSE4.1 optimizations
./test           # Run tests
```

## Quick Start

### Python Usage

#### Hand Evaluation
```python
import ompeval

# Create hand evaluator
evaluator = ompeval.HandEvaluator()

# Method 1: Using Hand objects (like C++)
hand = ompeval.Hand.empty()
hand += ompeval.Hand(51)  # As (Ace of spades)
hand += ompeval.Hand(48)  # Ah (Ace of hearts)
score = evaluator.evaluate(hand)
print(f"Pocket Aces score: {score}")

# Method 2: Using convenience function
score = ompeval.evaluate_hand(['As', 'Ah', '2s', '2h', '2c'])
print(f"Full house score: {score}")
```

#### Equity Calculation
```python
import ompeval

# Simple equity calculation
results = ompeval.calculate_equity(["AK", "QQ"])
print(f"AK equity: {results.equity[0]:.1%}")
print(f"QQ equity: {results.equity[1]:.1%}")

# With board cards
results = ompeval.calculate_equity(["AK", "QQ", "random"], board="AsKh2c")
for i, equity in enumerate(results.equity):
    print(f"Player {i+1}: {equity:.1%}")
```

#### Advanced Python Usage
```python
import ompeval

# Manual equity calculator with progress callback
calc = ompeval.EquityCalculator()

def progress_callback(results):
    print(f"Progress: {results.progress:.1%}, Speed: {results.interval_speed/1e6:.1f}M hands/s")

ranges = ["QQ+,AKs", "A2s+", "random"]
board = ompeval.parse_board("2c4c5h")
dead = ompeval.parse_board("Jc")

calc.start(ranges, board, dead, False, 2e-5, progress_callback, 0.5, 0)
calc.wait()

results = calc.get_results()
print(f"\nFinal results:")
for i, equity in enumerate(results.equity):
    print(f"{ranges[i]}: {equity:.2%} (wins: {results.wins[i]})")
```

### C++ Usage

#### Basic Hand Evaluation
```cpp
#include <omp/HandEvaluator.h>
#include <iostream>
using namespace omp;

int main()
{
    HandEvaluator eval;
    Hand h = Hand::empty(); // Final hand must include empty() exactly once!
    h += Hand(51) + Hand(48) + Hand(0) + Hand(1) + Hand(2); // AdAs2s2h2c
    std::cout << eval.evaluate(h) << std::endl; // 28684 = 7 * 4096 + 12
}
```

#### Basic Equity Calculation
```cpp
#include <omp/EquityCalculator.h>
#include <iostream>

int main()
{
    omp::EquityCalculator eq;
    eq.start({"AK", "QQ"});
    eq.wait();
    auto r = eq.getResults();
    std::cout << r.equity[0] << " " << r.equity[1] << std::endl;
}
```

#### Advanced C++ Usage
```cpp
#include <omp/EquityCalculator.h>
#include <iostream>
using namespace omp;
using namespace std;

int main()
{
    EquityCalculator eq;
    vector<CardRange> ranges{"QQ+,AKs,AcQc", "A2s+", "random"};
    uint64_t board = CardRange::getCardMask("2c4c5h");
    uint64_t dead = CardRange::getCardMask("Jc");
    double stdErrMargin = 2e-5; // stop when standard error below 0.002%
    
    auto callback = [&eq](const EquityCalculator::Results& results) {
        cout << results.equity[0] << " " << 100 * results.progress
                << " " << 1e-6 * results.intervalSpeed << endl;
        if (results.time > 5) // Stop after 5s
            eq.stop();
    };
    
    double updateInterval = 0.25; // Callback called every 0.25s.
    unsigned threads = 0; // max hardware parallelism (default)
    eq.start(ranges, board, dead, false, stdErrMargin, callback, updateInterval, threads);
    eq.wait();
    
    auto r = eq.getResults();
    cout << endl << r.equity[0] << " " << r.equity[1] << " " << r.equity[2] << endl;
    cout << r.wins[0] << " " << r.wins[1] << " " << r.wins[2] << endl;
    cout << r.hands << " " << r.time << " " << 1e-6 * r.speed << " " << r.stdev << endl;
}
```

## Python API Reference

### Classes

- **`HandEvaluator`**: Fast hand evaluation
  - `evaluate(hand)`: Returns numeric hand strength (higher = better)
  - `get_rank(hand)`: Returns hand rank category (0-9)
  - `get_rank_strength(hand)`: Returns strength within category

- **`Hand`**: Represents a poker hand
  - `Hand.empty()`: Create empty hand
  - `Hand(card_index)`: Create hand with single card
  - Supports `+`, `+=`, `-`, `-=` for combining hands

- **`EquityCalculator`**: Monte Carlo and exact equity calculation
  - `start(ranges, board, dead, enumerate, ...)`: Start calculation
  - `wait()`: Wait for completion
  - `get_results()`: Get current results
  - `stop()`: Stop calculation

- **`EquityResults`**: Calculation results
  - `equity`: List of equity percentages per player
  - `wins`: List of win counts per player
  - `ties`: List of tie counts per player
  - `hands`: Total hands simulated/enumerated
  - `time`: Calculation time in seconds
  - `speed`: Hands per second
  - `finished`: Whether calculation completed

- **`CardRange`**: Parse hand ranges
  - `CardRange("AK")`: Parse range string
  - `combinations()`: Get list of card combinations

### Utility Functions

- `card_to_string(index)`: Convert card index to string (e.g., 0 → "2s")
- `string_to_card(card)`: Convert card string to index (e.g., "As" → 51)
- `parse_board(cards)`: Parse board/dead cards to bitmask
- `evaluate_hand(cards)`: Evaluate hand from card strings
- `calculate_equity(ranges, board, dead)`: Simple equity calculation
- `hand_rank_name(rank)`: Get human-readable rank name

### Constants

- `RANK_COUNT`: 13 (2 through Ace)
- `SUIT_COUNT`: 4 (spades, hearts, diamonds, clubs)
- `CARD_COUNT`: 52

## Card Notation

Cards use standard notation:
- **Ranks**: 2, 3, 4, 5, 6, 7, 8, 9, T, J, Q, K, A
- **Suits**: s (spades), h (hearts), d (diamonds), c (clubs)
- **Examples**: As (Ace of spades), Kh (King of hearts), 2c (2 of clubs)

Hand ranges support EquiLab-style syntax:
- `AK`: All AK combinations (suited and offsuit)
- `AKs`: Only suited AK
- `AKo`: Only offsuit AK
- `AK+`: AK and better (AK, AQ, AJ, etc.)
- `22+`: Pocket pairs 22 and higher
- `A2s+`: Suited aces A2s through AKs
- `QQ+,AKs,AcQc`: Multiple ranges
- `random`: All possible hands

## Performance

The library provides excellent performance across languages:

### Hand Evaluator
- Evaluates hands with any number of cards from 0 to 7
- Multiple cards are combined in Hand objects for fast evaluation and caching
- 16-bit integer ranking for hand comparison (higher = better)
- Low memory usage (200kB lookup tables) and fast initialization (~10ms)
- Works on both 32-bit and 64-bit platforms (better performance on 64-bit)
- Uses SSE2/SSE4 when available

Performance comparison (millions of evaluations per second):
```
        TDMGCC5.1 64bit        TDMGCC5.1 32bit        VC2013 64bit
        OMP  SKPE  2+2   ACE   OMP  SKPE  2+2   ACE   OMP  SKPE  2+2   ACE
Seq:    775  223   1588  80    716  134   1122  75    691  204   1544  69
Rand1:  272  146   19    43    233  99    19    38    262  148   19    39
Rand2:  520              87    466              62    529              72
```

### Equity Calculator
- **Python**: ~200M hands/second (Monte Carlo)
- **C++**: 2-10x faster than EquiLab (per thread)
- Supports Monte Carlo simulation and full enumeration
- Up to 6 players supported
- Automatic multithreading
- Periodic callbacks with intermediate results

## Technical Details

### Hand Evaluator Algorithm
Originally based on SKPokerEval but completely rewritten with major improvements:
- Perfect hashing reduces lookup table from 36MB to 200kB
- Adjusted card rank multipliers allow 0-7 cards in hand
- Hand structure caches partial data for efficient enumeration
- Efficient flush checking using bit operations

### Equity Calculator Algorithm
- **Monte Carlo**: Random walk algorithm avoids full resampling after collisions
- **Enumeration**: Uses preflop suit and player isomorphism with caching
- Combines players with narrow ranges and eliminates conflicting combos
- Works well even with overlapping ranges where naive rejection sampling fails

## Examples

See `example.py` for complete Python examples demonstrating all features.

## Building for Development

### Requirements
- C++11 compatible compiler
- pybind11 (for Python bindings)
- Make (for Unix builds)

### Supported Compilers
Tested with:
- MSVC2013
- TDM-GCC 5.1.0
- MinGW64 6.1
- Clang 3.8.1 (Cygwin)
- g++ 4.8 (Debian)

## License

This project uses the MIT License. See LICENSE.txt for details.

### Third Party Libraries
- **libdivide**: Used for fast division operations. See LICENSE-libdivide.txt and http://libdivide.com/

## Contributing

This is a fork/modification of the original OMPEval library. Please ensure any contributions maintain compatibility with both C++ and Python interfaces.
