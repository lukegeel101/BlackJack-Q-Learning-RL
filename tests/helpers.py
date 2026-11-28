"""Shared test helpers: rigged shoes and hand-built decision states."""
from cardCounting import BlackjackEnv, Card, Hand, RANKS


def rigged_env(sequence, filler='7', base_bet=10):
    """An env whose shoe deals `sequence` in order, then `filler` cards.

    Deal order is: player, dealer upcard, player, dealer hole, then draws.
    """
    env = BlackjackEnv(num_decks=8, base_bet=base_bet)
    cards = [Card('S', v) for v in sequence] + [Card('S', filler)] * 40
    env.deck.set_cards(cards)
    env.counter.reset()
    return env


def make_state(cards, upcard, true_count=0.0, splitted=False, can_split=None):
    """A decision state for strategy-table tests (no env behind it)."""
    hand = Hand()
    hand.is_splitted = splitted
    for v in cards:
        hand.add_card(Card('S', v))
    if can_split is None:
        can_split = hand.can_split
    comp = {r: 32 for r in RANKS}
    return {
        'dealer_up_card': upcard,
        'player_hand': hand,
        'player_value': hand.value,
        'is_soft': hand.is_soft,
        'can_split': can_split,
        'running_count': 0,
        'true_count': true_count,
        'decks_remaining': 8.0,
        'card_distribution': comp,
        'bet': 1,
    }
