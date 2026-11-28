"""Blackjack environment: shoe, hands, Hi-Lo counter and the round engine.

Rules
-----
8-deck shoe (configurable), reshuffled once 350 of 416 cards are out, dealer
hits soft 17, blackjack pays 3:2, double on any two cards including after a
split, split up to 4 hands, split aces get one card each, late surrender on
the first two cards of an un-split hand, and a US-style peek for dealer
blackjack on a ten or ace upcard. Insurance is not modelled.

Information model
-----------------
What a player may know is exactly the set of cards that have been turned face
up. The dealer's hole card is dealt at the start of every round and stays face
down until the round is settled, so:

* `state['card_distribution']` is the composition of the UNSEEN cards: the
  cards still in the shoe plus the face-down hole card. It never reveals what
  the hole card is.
* the Hi-Lo running count only includes face-up cards, and the hole card is
  always added to it when the round ends, including when the player busted or
  surrendered and the dealer never had to play.

Both points were bugs in an earlier version (see docs/gotchas.md): the
composition excluded the hole card, which let a network read it, and the hole
card was never counted when the player busted.

Round protocol
--------------
    pre = env.begin_round()          # shuffles if needed; pre-deal information
    state = env.reset(bet)           # deals the round
    if env.no_player_action: ...     # a natural settled the round; step once
    state, reward, done = env.step(action)

`play_round` wraps that loop and is what every harness in the repo uses.
"""

import random

RANKS = ('2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A')
SUITS = ('H', 'D', 'C', 'S')
HILO_TAGS = {'2': 1, '3': 1, '4': 1, '5': 1, '6': 1,
             '7': 0, '8': 0, '9': 0,
             '10': -1, 'J': -1, 'Q': -1, 'K': -1, 'A': -1}
_POINTS = {r: (11 if r == 'A' else 10 if r in ('J', 'Q', 'K') else int(r))
           for r in RANKS}

# Action codes accepted by BlackjackEnv.step().
HIT, STAND, DOUBLE, SPLIT, SURRENDER = 0, 1, 2, 3, 4

MAX_HANDS = 4


class Card:
    __slots__ = ('suit', 'value')

    def __init__(self, suit, value):
        self.suit = suit
        self.value = value

    def get_value(self):
        """Point value, with an ace as 11 (Hand downgrades it when needed)."""
        return _POINTS[self.value]

    def __repr__(self):
        return f"{self.value}{self.suit}"


class Deck:
    """A shoe of `num_decks` decks, dealt from the front."""

    def __init__(self, num_decks=8, shuffle_after=None):
        self.num_decks = num_decks
        # 350 of 416 cards is about 84% penetration; scale it for other sizes.
        self.shuffle_after = (shuffle_after if shuffle_after is not None
                              else round(num_decks * 52 * 350 / 416))
        self.reset()

    def reset(self):
        self.cards = [Card(suit, value)
                      for _ in range(self.num_decks)
                      for suit in SUITS
                      for value in RANKS]
        random.shuffle(self.cards)
        self._pos = 0
        # Per-rank tally of the cards still in the shoe, kept up to date on
        # every deal so reading the composition never rescans the shoe.
        self._counts = {v: 4 * self.num_decks for v in RANKS}

    def set_cards(self, cards):
        """Replace the shoe with an explicit list of cards (already ordered).
        Used to replay one composition many times."""
        self.cards = list(cards)
        self._pos = 0
        self._counts = {v: 0 for v in RANKS}
        for card in self.cards:
            self._counts[card.value] += 1

    def deal(self):
        if self._pos >= len(self.cards):
            return None
        card = self.cards[self._pos]
        self._pos += 1
        self._counts[card.value] -= 1
        return card

    @property
    def num_dealt(self):
        return self._pos

    def cards_remaining(self):
        return len(self.cards) - self._pos

    def needs_shuffle(self):
        return self._pos >= self.shuffle_after

    def get_card_count(self):
        """Count of each rank still in the shoe (a fresh dict, all 13 keys)."""
        return dict(self._counts)


class Hand:
    def __init__(self):
        self.cards = []
        self.value = 0
        self.aces = 0
        self.is_soft = False
        self.is_blackjack = False
        self.can_split = False
        self.is_splitted = False
        # Set on both hands created by splitting aces. They receive exactly
        # one card each: no hit, no double, no re-split.
        self.is_split_aces = False
        self.surrendered = False

    def add_card(self, card):
        self.cards.append(card)
        self._calculate_value()
        self._check_split()

    def _calculate_value(self):
        self.value = 0
        self.aces = 0
        for card in self.cards:
            if card.value == 'A':
                self.aces += 1
            self.value += card.get_value()

        # Downgrade aces from 11 to 1 as needed to avoid busting.
        while self.aces > 0 and self.value > 21:
            self.value -= 10
            self.aces -= 1

        # Soft: an ace is still counted as 11.
        self.is_soft = self.aces > 0

        # A natural is 21 on the first two cards of an un-split hand.
        # Recomputed on every card so a third card clears the flag.
        self.is_blackjack = (len(self.cards) == 2
                             and self.value == 21
                             and not self.is_splitted)

    def _check_split(self):
        self.can_split = (len(self.cards) == 2
                          and self.cards[0].value == self.cards[1].value)

    def is_busted(self):
        return self.value > 21

    def get_first_card(self):
        return self.cards[0] if self.cards else None

    def __repr__(self):
        return f"{', '.join(str(c) for c in self.cards)} ({self.value})"


class CardCounter:
    """Hi-Lo running count over the cards that have been turned face up."""

    def __init__(self, num_decks=8):
        self.num_decks = num_decks
        self.reset()

    def reset(self):
        self.running_count = 0
        self.decks_remaining = float(self.num_decks)

    def update_count(self, card):
        self.running_count += HILO_TAGS[card.value]

    def update_decks_remaining(self, unseen_cards):
        self.decks_remaining = unseen_cards / 52

    @property
    def true_count(self):
        return self.running_count / max(self.decks_remaining, 0.5)

    def __repr__(self):
        return (f"Running Count: {self.running_count}, "
                f"True Count: {self.true_count:.2f}, "
                f"Decks Remaining: {self.decks_remaining:.2f}")


class BlackjackEnv:
    def __init__(self, num_decks=8, base_bet=1, record_history=False):
        self.num_decks = num_decks
        self.base_bet = base_bet
        # One dict per settled hand. Off by default: it grows without bound
        # (about 2.6 GB over a 5M-hand run).
        self.record_history = record_history
        self.results_history = []
        self.deck = Deck(num_decks)
        self.counter = CardCounter(num_decks)
        self.player_hands = []
        self.dealer_hand = None
        self.bets = []
        self.current_hand_index = 0
        self.game_over = True
        self.hole_revealed = True
        self.dealer_pre_bj = False
        self.no_player_action = False
        self.num_hands_played = 0

    # ------------------------------------------------------------------
    # Information available to the player
    # ------------------------------------------------------------------

    def _hole_hidden(self):
        return (not self.hole_revealed and self.dealer_hand is not None
                and len(self.dealer_hand.cards) >= 2)

    def unseen_cards(self):
        """Number of cards the player has not seen (shoe + face-down hole)."""
        return self.deck.cards_remaining() + (1 if self._hole_hidden() else 0)

    def unseen_composition(self):
        """Per-rank counts of the unseen cards. The face-down hole card is
        included, so this does not reveal which card it is."""
        comp = self.deck.get_card_count()
        if self._hole_hidden():
            comp[self.dealer_hand.cards[1].value] += 1
        return comp

    def _see(self, card):
        self.counter.update_count(card)

    def _reveal_hole(self):
        if not self.hole_revealed:
            self.hole_revealed = True
            self._see(self.dealer_hand.cards[1])

    def _sync_counter(self):
        self.counter.update_decks_remaining(self.unseen_cards())

    # ------------------------------------------------------------------
    # Round lifecycle
    # ------------------------------------------------------------------

    def begin_round(self):
        """Shuffle if the cut card is out and return what the player knows
        BEFORE the deal. Bets must be sized from this, never from the
        post-deal state: the post-deal count is correlated with the cards the
        player was just dealt."""
        if self.deck.needs_shuffle():
            self.deck.reset()
            self.counter.reset()
        self._sync_counter()
        tc = self.counter.true_count
        return {
            'true_count': tc,
            'pre_true_count': tc,
            'running_count': self.counter.running_count,
            'decks_remaining': self.counter.decks_remaining,
            'card_distribution': self.deck.get_card_count(),
            'cards_remaining': self.deck.cards_remaining(),
            'total_cards': self.num_decks * 52,
        }

    def reset(self, bet=None):
        """Deal a new round and return the first decision state."""
        if self.deck.needs_shuffle():
            self.deck.reset()
            self.counter.reset()

        self.player_hands = [Hand()]
        self.dealer_hand = Hand()
        self.bets = [self.base_bet if bet is None else bet]
        self.current_hand_index = 0
        self.game_over = False
        self.hole_revealed = False
        self.dealer_pre_bj = False

        player = self.player_hands[0]
        for card_number in range(2):
            card = self.deck.deal()
            player.add_card(card)
            self._see(card)
            # Dealer: upcard face up, then the hole card face down.
            card = self.deck.deal()
            self.dealer_hand.add_card(card)
            if card_number == 0:
                self._see(card)

        # US peek: on a ten or ace upcard the dealer checks for a natural
        # before the player acts.
        upcard_val = self.dealer_hand.cards[0].get_value()
        if upcard_val in (10, 11) and self.dealer_hand.is_blackjack:
            self.dealer_pre_bj = True
            self._reveal_hole()

        # A natural on either side settles the round with no player decision.
        self.no_player_action = self.dealer_pre_bj or player.is_blackjack
        self._sync_counter()
        return self._get_state()

    def _get_state(self):
        if self.current_hand_index >= len(self.player_hands):
            return None
        hand = self.player_hands[self.current_hand_index]
        dealer_card = self.dealer_hand.get_first_card()
        return {
            'dealer_up_card': dealer_card.get_value() if dealer_card else 0,
            'player_hand': hand,
            'player_value': hand.value,
            'is_soft': hand.is_soft,
            # A pair can only be split while fewer than MAX_HANDS are in
            # play, and split aces can never be re-split.
            'can_split': (hand.can_split
                          and not hand.is_split_aces
                          and len(self.player_hands) < MAX_HANDS),
            'running_count': self.counter.running_count,
            'true_count': self.counter.true_count,
            'decks_remaining': self.counter.decks_remaining,
            'card_distribution': self.unseen_composition(),
            'bet': self.bets[self.current_hand_index],
        }

    def _hit(self, hand):
        card = self.deck.deal()
        hand.add_card(card)
        self._see(card)

    def step(self, action):
        """Take an action; return (state, reward, done).

        The reward is zero until the round is settled, then the total result
        of every hand in the round.
        """
        if self.game_over:
            return self._get_state(), 0, True

        if self.no_player_action:
            return self._settle()

        hand = self.player_hands[self.current_hand_index]
        advance = False

        if action == HIT:
            self._hit(hand)
            advance = hand.is_busted()

        elif action == STAND:
            advance = True

        elif action == DOUBLE:
            if len(hand.cards) == 2:
                self.bets[self.current_hand_index] *= 2
                self._hit(hand)
                advance = True
            else:
                # Not legal after a hit: treated as a plain hit.
                self._hit(hand)
                advance = hand.is_busted()

        elif action == SPLIT:
            if (hand.can_split and not hand.is_split_aces
                    and len(self.player_hands) < MAX_HANDS):
                is_ace_split = hand.cards[0].value == 'A'
                new_hand = Hand()
                # Both halves are split hands: 21 on them is not a natural.
                new_hand.is_splitted = True
                hand.is_splitted = True
                if is_ace_split:
                    hand.is_split_aces = True
                    new_hand.is_split_aces = True

                new_hand.add_card(hand.cards.pop())
                hand._calculate_value()
                hand._check_split()

                self._hit(hand)
                self._hit(new_hand)

                self.player_hands.append(new_hand)
                self.bets.append(self.bets[self.current_hand_index])
            else:
                # Not legal here: treated as a plain hit.
                self._hit(hand)
                advance = hand.is_busted()

        elif action == SURRENDER:
            # Late surrender: first action of the original un-split hand.
            # Anywhere else it is treated as a stand.
            if (len(hand.cards) == 2 and not hand.is_splitted
                    and len(self.player_hands) == 1):
                hand.surrendered = True
            advance = True

        if advance:
            self.current_hand_index += 1
        # Split aces receive one card each and no decisions, so they are
        # never offered to the player.
        while (self.current_hand_index < len(self.player_hands)
               and self.player_hands[self.current_hand_index].is_split_aces):
            self.current_hand_index += 1

        if self.current_hand_index >= len(self.player_hands):
            return self._settle()

        self._sync_counter()
        return self._get_state(), 0, False

    def _settle(self):
        """Reveal the hole card, play out the dealer if any hand needs it,
        and pay every hand."""
        self.game_over = True
        self.current_hand_index = len(self.player_hands)
        # The hole card is always turned over when the round ends.
        self._reveal_hole()
        live = [h for h in self.player_hands
                if not h.is_busted() and not h.surrendered]
        # The dealer only draws when a live hand still has to be beaten. A
        # player natural is paid without the dealer drawing.
        if not self.dealer_pre_bj and any(not h.is_blackjack for h in live):
            # H17: hit until 17 or more, and hit soft 17.
            while (self.dealer_hand.value < 17
                   or (self.dealer_hand.value == 17 and self.dealer_hand.is_soft)):
                self._hit(self.dealer_hand)
        self._sync_counter()
        reward = self._calculate_rewards()
        self.num_hands_played += 1
        return None, reward, True

    def _calculate_rewards(self):
        total_reward = 0
        dealer = self.dealer_hand
        for hand, bet in zip(self.player_hands, self.bets):
            if hand.surrendered:
                reward, result = -bet / 2.0, "Surrender"
            elif hand.is_busted():
                reward, result = -bet, "Bust"
            elif hand.is_blackjack and not dealer.is_blackjack:
                reward, result = bet * 1.5, "Blackjack"
            elif hand.is_blackjack and dealer.is_blackjack:
                reward, result = 0, "Push (Both Blackjack)"
            elif dealer.is_blackjack:
                reward, result = -bet, "Dealer Blackjack"
            elif dealer.is_busted():
                reward, result = bet, "Dealer Bust"
            elif hand.value > dealer.value:
                reward, result = bet, "Win"
            elif hand.value < dealer.value:
                reward, result = -bet, "Lose"
            else:
                reward, result = 0, "Push"

            total_reward += reward
            if self.record_history:
                self.results_history.append({
                    'hand_num': self.num_hands_played,
                    'result': result,
                    'reward': reward,
                    'running_count': self.counter.running_count,
                    'true_count': self.counter.true_count,
                    'dealer_hand': str(dealer),
                    'player_hand': str(hand),
                })
        return total_reward


def play_round(env, choose_action, bet=None):
    """Deal and play one round; return its total reward.

    `choose_action(state)` is only called when the player really has a
    decision: rounds settled by a natural never reach it.
    """
    state = env.reset(bet)
    if env.no_player_action:
        _, reward, _ = env.step(STAND)
        return reward
    reward, done = 0.0, False
    while not done:
        state, r, done = env.step(choose_action(state))
        reward += r
    return reward
