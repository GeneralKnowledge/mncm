"""Fixed category lists with morphological aliases (spec v2.2 §4.4). Frozen before training."""
import re

# Held-out categories: every group whose captions mention one of these goes to the category-OOD set.
HELD_OUT = {
    "horse": {"horse", "horses", "pony", "ponies"},
    "skateboard": {"skateboard", "skateboards", "skateboarder", "skateboarders", "skateboarding", "skater", "skaters"},
    "surf": {"surf", "surfs", "surfer", "surfers", "surfing", "surfboard", "surfboards"},
    "rain": {"rain", "rains", "raining", "rained", "rainy", "rainfall", "raindrop", "raindrops", "drizzle"},
    "door": {"door", "doors", "doorway"},
    "birds": {"bird", "birds", "birdsong", "chirp", "chirps", "chirping", "tweet", "tweeting"},
}

# Semantic categories for hard negatives, probes and category-matched chance. Order = priority
# (rarer / more specific first) when an item needs a single primary category.
SEMANTIC = {
    "dog": {"dog", "dogs", "puppy", "puppies", "bark", "barks", "barking"},
    "bike": {"bike", "bikes", "bicycle", "bicycles", "bicyclist", "cyclist", "biker", "bmx"},
    "car": {"car", "cars", "vehicle", "vehicles", "truck", "trucks", "bus", "motorcycle"},
    "train": {"train", "trains", "railway"},
    "engine": {"engine", "engines", "motor", "motors"},
    "machine": {"machine", "machines", "machinery"},
    "traffic": {"traffic"},
    "music": {"music", "guitar", "piano", "drum", "drums", "singing", "sings", "song"},
    "footsteps": {"footsteps", "footstep"},
    "wind": {"wind", "windy", "breeze"},
    "snow": {"snow", "snowy", "snowboard", "snowboarder", "ski", "skis", "skiing", "skier"},
    "ocean": {"ocean", "sea", "wave", "waves"},
    "river": {"river", "stream", "creek", "lake"},
    "pool": {"pool"},
    "beach": {"beach", "sand", "sandy", "shore"},
    "mountain": {"mountain", "mountains", "hill", "hills", "cliff", "rock", "rocks"},
    "ball": {"ball", "balls", "soccer", "football", "basketball", "tennis"},
    "water": {"water", "splash", "splashes", "splashing", "dripping", "drips", "pouring"},
    "grass": {"grass", "grassy", "field", "fields", "park", "lawn"},
    "street": {"street", "streets", "road", "roads", "sidewalk", "city"},
    "crowd": {"crowd", "crowds", "audience"},
    "child": {"child", "children", "kid", "kids", "baby", "toddler", "boy", "boys", "girl", "girls"},
    "woman": {"woman", "women", "lady"},
    "man": {"man", "men", "guy"},
    "people": {"people", "person", "persons", "someone"},
}

_WORD = re.compile(r"[a-z]+")


def words(texts):
    return set(_WORD.findall(" ".join(texts).lower()))


def held_out(texts):
    w = words(texts)
    return sorted(c for c, al in HELD_OUT.items() if w & al)


def semantic(texts):
    """All matching semantic categories, priority order."""
    w = words(texts)
    return [c for c, al in SEMANTIC.items() if w & al]
