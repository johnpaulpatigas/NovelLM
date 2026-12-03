"""Original synthetic literary passages used by tokenizer tests."""

from typing import Dict

DESCRIPTIVE_PROSE = (
    "Morning gathered slowly over the moor, pale as milk in a cracked cup. "
    "The heather leaned eastward, every leaf beaded with rain, and the old "
    "stone wall carried a green fur of moss along its spine."
)

DIALOGUE = (
    "\u201cYou came back,\u201d she said. \u201cI did not think you would.\u201d\n\n"
    "\u201cNeither did I,\u201d he answered, \u201cbut the road kept turning me "
    "around until I had no choice but to follow it.\u201d"
)

DIALOGUE_ATTRIBUTION = (
    "Elowen set down the lantern. \u201cThe door was open when I arrived,\u201d "
    "she said quietly, \u201cand there was no one inside.\u201d\n\n"
    "Mister Vaskerly frowned at the threshold. \u201cOpen,\u201d he repeated, "
    "as though the word had a second, less comfortable meaning."
)

INTERNAL_THOUGHTS = (
    "She watched the candle gutter and thought: *If I speak now, I will never "
    "be able to take the words back.* The room smelled of wet wool and old "
    "letters, and somewhere below the floor a pipe ticked like a patient clock."
)

LONG_PARAGRAPH = (
    "Beyond the last fence the path divided, one branch climbing toward the "
    "ruined observatory and the other slipping down through bracken to the "
    "shore; Elowen had walked both before, though never at this hour, and she "
    "remembered how the wind changed on the ridge, how it carried the mineral "
    "smell of the sea over the sweet rot of leaves, and how the gulls wheeled "
    "above the drowned chapel as if they alone understood what the tide had "
    "taken. She buttoned her coat, checked the clasp of the satchel, and chose "
    "the higher road, because the lower one passed the place where the "
    "fisherman had found the bell, and she was not yet ready to hear its story "
    "again."
)

SHORT_PARAGRAPHS = "The bell rang once.\n\nNo one answered.\n\nShe waited.\n\nThe rain began."

CHAPTER_HEADING = (
    "Chapter Four\n\nThe Salt Archive\n\n"
    "By the time the lamps were lit, the archive had filled with the smell of "
    "the harbor."
)

SCENE_BREAK = (
    "He closed the ledger and pressed his palms flat against the desk.\n\n"
    "* * *\n\n"
    "Three days later, the first letter arrived from Wickmoor."
)

CONTRACTIONS = (
    "She couldn't remember whether they'd promised to meet, but she wouldn't "
    "have blamed him if he'd forgotten; it wasn't as though the ferry ran on "
    "time in weather like that."
)

POSSESSIVES = (
    "Elowen's gloves were drying by the stove, and the innkeeper's cat had "
    "claimed the warmest chair. The travelers' boots left dark prints across "
    "the floorboards, while the children's laughter drifted in from the yard."
)

QUOTATION_MARKS = (
    "\u201cDid you hear that?\u201d asked Mara.\n\n"
    "\u201cHear what?\u201d\n\n"
    "\u201cThe bell. It rang twice, then stopped.\u201d\n\n"
    "He tilted his head. \u201cI heard only the wind.\u201d"
)

CURLY_APOSTROPHES = (
    "The baker\u2019s daughter called it the widow\u2019s window, though nobody "
    "could recall a widow ever having lived there. \u2018It\u2019s the light,\u2019 "
    "she insisted. \u2018The light makes people remember things.\u2019"
)

EM_DASHES = (
    "The letter\u2014folded twice, sealed with blue wax\u2014had waited beneath "
    "the clock for seventeen years. Elowen read it once, then again\u2014more "
    "slowly this time\u2014and set it down beside the cold tea."
)

ELLIPSES = (
    "\u201cI thought you knew,\u201d she said. \u201cThe house\u2026 the whole "
    "estate\u2026 it was never yours. Not really.\u201d He stared past her at "
    "the window, and the silence between them lengthened\u2026"
)

ITALIC_MARKERS = (
    "The inscription read: *Here lies the keeper of small lights.* Beneath it, "
    "in a different hand, someone had added, *He was afraid of the dark.*"
)

UNCOMMON_NAMES = (
    "Threnn Vaskerly met Elowen Marrow at the edge of the Glimmerthorn, where "
    "the road bent around a cairn built by the vanished Osserfolk. \u201cYou "
    "are late, Threnn,\u201d she said. \u201cThe Sorrowglass is already singing.\u201d"
)

INVENTED_VOCABULARY = (
    "The glimmerthorn flowers only when the brumewind turns, and the "
    "sorrowglass hums with what the old maps call a \u2018quiet tide.\u2019 "
    "No scholar in Wickmoor could explain the threnning, though every child "
    "knew to leave a copper spoon at the door."
)

NUMBERS_AND_ABBREVIATIONS = (
    "At 6:45 a.m., Dr. Vaskerly left No. 12 Wickmoor Lane and walked to the "
    "station. The 8:10 train was late by seventeen minutes; by 9:03 he had "
    "read the letter twice, and by noon he had forgotten the date entirely."
)

WHITESPACE_AND_BOUNDARIES = (
    "Chapter Nine\tThe Long Night\r\n\r\n"
    "  The first line was indented by two spaces.\u00a0\r\n"
    "\tThe second line began with a tab.\r\n\r\n\r\n"
    "The final paragraph ended with a newline.\n"
)

EMPTY = ""

LITERARY_FIXTURES: Dict[str, str] = {
    "descriptive_prose": DESCRIPTIVE_PROSE,
    "dialogue": DIALOGUE,
    "dialogue_attribution": DIALOGUE_ATTRIBUTION,
    "internal_thoughts": INTERNAL_THOUGHTS,
    "long_paragraph": LONG_PARAGRAPH,
    "short_paragraphs": SHORT_PARAGRAPHS,
    "chapter_heading": CHAPTER_HEADING,
    "scene_break": SCENE_BREAK,
    "contractions": CONTRACTIONS,
    "possessives": POSSESSIVES,
    "quotation_marks": QUOTATION_MARKS,
    "curly_apostrophes": CURLY_APOSTROPHES,
    "em_dashes": EM_DASHES,
    "ellipses": ELLIPSES,
    "italic_markers": ITALIC_MARKERS,
    "uncommon_names": UNCOMMON_NAMES,
    "invented_vocabulary": INVENTED_VOCABULARY,
    "numbers_and_abbreviations": NUMBERS_AND_ABBREVIATIONS,
    "whitespace_and_boundaries": WHITESPACE_AND_BOUNDARIES,
    "empty": EMPTY,
}
