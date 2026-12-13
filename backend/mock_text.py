"""Keyword banks and sentence templates for the mock engine (STEERING_MOCK=1).

Each concept has a positive pole (α > 0) and a negative pole (α < 0). Templates contain
``{slot}`` placeholders that are resolved *when the word is emitted*, so moving a slider
mid-sentence changes the very next word.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Pole:
    adjectives: tuple[str, ...]
    adverbs: tuple[str, ...]
    verbs: tuple[str, ...]
    nouns: tuple[str, ...]
    sentences: tuple[str, ...]


@dataclass(frozen=True)
class ConceptBank:
    positive: Pole
    negative: Pole


BANKS: dict[str, ConceptBank] = {
    "tension": ConceptBank(
        positive=Pole(
            adjectives=("tense", "taut", "brittle", "ominous", "airless", "strained"),
            adverbs=("nervously", "warily", "tightly", "anxiously"),
            verbs=("tightened", "trembled", "clenched", "strained", "froze"),
            nouns=("dread", "silence", "pressure", "deadline", "knot"),
            sentences=(
                "A {adjective} silence pressed against the {noun}, and nothing moved {adverb}.",
                "Her pulse {verb} as the {adjective} air waited for something to break.",
                "Every second felt {adjective}, like a wire pulled one {noun} too far.",
            ),
        ),
        negative=Pole(
            adjectives=("calm", "gentle", "soothing", "relaxed", "easy", "restful"),
            adverbs=("peacefully", "softly", "easily", "lazily"),
            verbs=("settled", "relaxed", "softened", "eased", "unwound"),
            nouns=("calm", "comfort", "stillness", "warmth", "ease"),
            sentences=(
                "A {adjective} warmth settled over the {noun}, and everything felt {adverb} fine.",
                "She {verb} into the {adjective} quiet, with no worries left to hold.",
            ),
        ),
    ),
    "surprise": ConceptBank(
        positive=Pole(
            adjectives=("sudden", "unexpected", "startling", "bizarre", "impossible", "wild"),
            adverbs=("suddenly", "abruptly", "without warning", "out of nowhere"),
            verbs=("burst", "erupted", "flipped", "exploded", "gasped"),
            nouns=("twist", "shock", "reversal", "surprise", "flash"),
            sentences=(
                "Then, {adverb}, the {noun} {verb} into something {adjective}.",
                "Nobody expected the {adjective} {noun}; it arrived {adverb}.",
                "She gasped, because the {noun} had {verb} and everything was {adjective}.",
            ),
        ),
        negative=Pole(
            adjectives=("predictable", "routine", "familiar", "expected", "ordinary", "steady"),
            adverbs=("as usual", "on schedule", "predictably", "as always"),
            verbs=("repeated", "continued", "followed", "carried on", "resumed"),
            nouns=("routine", "habit", "pattern", "schedule", "rhythm"),
            sentences=(
                "Everything went {adverb}; the {noun} {verb} just like yesterday.",
                "It was a {adjective} morning, and the {noun} {verb} as expected.",
            ),
        ),
    ),
    "action": ConceptBank(
        positive=Pole(
            adjectives=("fast", "frantic", "explosive", "relentless", "fierce", "breathless"),
            adverbs=("quickly", "furiously", "at full speed", "in a blur"),
            verbs=("sprinted", "lunged", "slammed", "leapt", "tore", "dodged"),
            nouns=("chase", "impact", "sprint", "scramble", "momentum"),
            sentences=(
                "She {verb} across the room {adverb}, knocking a {adjective} {noun} aside.",
                "The {noun} turned {adjective}: they {verb}, ducked, and {verb} again {adverb}.",
                "Chairs scattered as the {adjective} {noun} {verb} through the doorway.",
            ),
        ),
        negative=Pole(
            adjectives=("still", "idle", "slow", "unhurried", "motionless", "sleepy"),
            adverbs=("slowly", "idly", "without hurry", "quietly"),
            verbs=("waited", "lingered", "drifted", "paused", "rested"),
            nouns=("pause", "afternoon", "stillness", "drift", "lull"),
            sentences=(
                "She {verb} by the window, {adverb} watching the {adjective} {noun}.",
                "Nothing happened; the {adjective} {noun} simply {verb}.",
            ),
        ),
    ),
    "mystery": ConceptBank(
        positive=Pole(
            adjectives=("strange", "hidden", "cryptic", "uncanny", "shadowed", "forgotten"),
            adverbs=("somehow", "inexplicably", "in secret", "faintly"),
            verbs=("whispered", "vanished", "lingered", "flickered", "unfolded"),
            nouns=("secret", "riddle", "shadow", "symbol", "echo", "key"),
            sentences=(
                "Behind the {adjective} door, a {noun} {verb}, {adverb} out of reach.",
                "No one could explain the {adjective} {noun}; it had {verb} {adverb}.",
                "A {adjective} {noun} was scratched into the table, older than the house.",
            ),
        ),
        negative=Pole(
            adjectives=("obvious", "plain", "clear", "explained", "open", "simple"),
            adverbs=("clearly", "plainly", "openly", "obviously"),
            verbs=("explained", "showed", "clarified", "revealed", "announced"),
            nouns=("answer", "label", "explanation", "fact", "sign"),
            sentences=(
                "The {noun} was {adjective}, and the note {verb} everything {adverb}.",
                "It was a {adjective} {noun}; the manual {verb} it in one line.",
            ),
        ),
    ),
}

# Neutral scene setting — used when no concept is active.
NEUTRAL_SENTENCES: tuple[str, ...] = (
    "The kitchen was quiet, and morning light lay across the counter.",
    "A kettle sat on the stove next to a bowl of ripe apples.",
    "She wiped the table, set out two cups, and read the note on the fridge.",
    "Outside, a neighbor watered the garden while the radio hummed in the next room.",
    "The clock above the sink ticked on, and the day went about its business.",
    "He opened the window and let the cool air move through the room.",
)

# Words that nudge neutral sentences toward the active concept.
SLOTS: tuple[str, ...] = ("adjective", "adverb", "verb", "noun")
