"""
OMPEval Python Package - Fast Texas Hold'em poker evaluation and equity calculation

This package provides Python bindings for the OMPEval C++ library.

Main classes:
- Hand: Represents a poker hand
- HandEvaluator: Evaluates poker hands 
- EquityCalculator: Calculates equity between hand ranges
- CardRange: Utility for parsing hand ranges and board cards

Example usage:
    >>> import ompeval
    >>> evaluator = ompeval.HandEvaluator()
    >>> hand = ompeval.Hand.empty() + ompeval.Hand(51) + ompeval.Hand(48)  # AsAh
    >>> evaluator.evaluate(hand)
    
    >>> calc = ompeval.EquityCalculator()
    >>> calc.start(["AK", "QQ"])
    >>> calc.wait()
    >>> results = calc.get_results()
    >>> print(f"AK equity: {results.equity[0]:.1%}")
"""

from .ompeval_py import *

__version__ = "0.1.0"
__all__ = [
    "Hand",
    "HandEvaluator", 
    "EquityCalculator",
    "EquityResults",
    "CardRange",
    "card_to_string",
    "string_to_card", 
    "parse_board",
    "RANK_COUNT",
    "SUIT_COUNT", 
    "CARD_COUNT"
]

# Convenience functions
def evaluate_hand(cards):
    """
    Evaluate a hand from a list of card strings.
    
    Args:
        cards: List of card strings like ['As', 'Ah', '2s', '2h', '2c']
        
    Returns:
        Hand evaluation score (higher is better)
    """
    evaluator = HandEvaluator()
    hand = Hand.empty()
    for card in cards:
        hand += Hand(string_to_card(card))
    return evaluator.evaluate(hand)

def calculate_equity(ranges, board="", dead=""):
    """
    Calculate equity between hand ranges.
    
    Args:
        ranges: List of range strings like ["AK", "QQ+", "random"]
        board: Board cards string like "AsKh2c" (optional)
        dead: Dead cards string (optional)
        
    Returns:
        EquityResults object with equity, wins, ties etc.
    """
    calc = EquityCalculator()
    board_mask = parse_board(board) if board else 0
    dead_mask = parse_board(dead) if dead else 0
    # Use start method with board and dead cards
    calc.start(ranges, board_mask, dead_mask)
    calc.wait()
    return calc.get_results()

def hand_rank_name(rank):
    """Get human readable name for hand rank category."""
    names = [
        "High Card", "Pair", "Two Pair", "Three of a Kind", 
        "Straight", "Flush", "Full House", "Four of a Kind", 
        "Straight Flush", "Royal Flush"
    ]
    return names[rank] if 0 <= rank < len(names) else "Unknown" 