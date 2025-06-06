#!/usr/bin/env python3
"""
Example usage of OMPEval Python bindings.
"""

import ompeval

def basic_hand_evaluation():
    """Basic hand evaluation example."""
    print("=== Hand Evaluation ===")
    
    evaluator = ompeval.HandEvaluator()
    
    # Create a hand: As Ah 2s 2h 2c (full house)
    hand = ompeval.Hand.empty()
    hand += ompeval.Hand(51)  # As
    hand += ompeval.Hand(48)  # Ah
    hand += ompeval.Hand(0)   # 2s
    hand += ompeval.Hand(1)   # 2h
    hand += ompeval.Hand(2)   # 2c
    
    score = evaluator.evaluate(hand)
    rank = evaluator.get_rank(hand)
    strength = evaluator.get_rank_strength(hand)
    
    print(f"Hand: {hand}")
    print(f"Score: {score}")
    print(f"Rank: {rank} ({ompeval.hand_rank_name(rank)})")
    print(f"Strength: {strength}")
    
    # Using convenience function
    cards = ['As', 'Ah', '2s', '2h', '2c']
    score2 = ompeval.evaluate_hand(cards)
    print(f"Same hand using convenience function: {score2}")
    assert score == score2

def equity_calculation():
    """Equity calculation example."""
    print("\n=== Equity Calculation ===")
    
    # AK vs QQ preflop
    ranges = ["AK", "QQ"]
    results = ompeval.calculate_equity(ranges)
    
    print(f"AK vs QQ:")
    print(f"AK equity: {results.equity[0]:.1%}")
    print(f"QQ equity: {results.equity[1]:.1%}")
    print(f"Hands simulated: {results.hands}")
    print(f"Time: {results.time:.3f}s")
    
    # Three-way with board
    print(f"\nThree-way on As Kh 2c board:")
    ranges2 = ["AK", "QQ", "random"]
    results2 = ompeval.calculate_equity(ranges2, board="AsKh2c")
    
    for i, r in enumerate(ranges2):
        print(f"{r} equity: {results2.equity[i]:.1%}")

def advanced_equity():
    """Advanced equity calculation with board and dead cards."""
    print("\n=== Advanced Equity Calculation ===")
    
    # Use convenience function for complex ranges with board
    ranges = ["QQ", "AKs", "random"]
    results = ompeval.calculate_equity(ranges, board="2c4c5h", dead="Jc")
    
    print(f"Results with board 2c4c5h and dead card Jc:")
    for i, r in enumerate(ranges):
        print(f"{r}: equity={results.equity[i]:.2%}, wins={results.wins[i]}")

if __name__ == "__main__":
    basic_hand_evaluation()
    equity_calculation()
    advanced_equity() 