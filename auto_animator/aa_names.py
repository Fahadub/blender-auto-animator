"""Auto Animator - what a model is, judged by its name (pure Python, no numpy, no bpy).

English, Arabic and Chinese names are understood. The name is only a hint: the shape of
the mesh can overrule it (see analyze() in aa_core).
"""
import re

# English, first match wins. Words that are part of other words carry \b.
_EN = [
    ("prop",      r"\b(cart|vehicle|car|wagon|truck|wheelbarrow|statue|knife|spoon|fork|wrench)\b"),
    ("blob",      r"wisp|ghost|ghoul|spirit|jelly|wight|wraith|slime|\bblob\b|\booze\b"),
    ("flyer",     r"hexbat|\bbat\b|\bmoth\b|\bmoth-|wickmoth|butterfl|prismfly|\bfly\b|dragonfl|firefl|bumble|\bbee\b|hornet|wasp|cicada|kite ray|dandepuff|glintling"),
    ("winged",    r"dragon|drake|wyvern|griffin|gryphon|chimera|pegasus|phoenix|gargoyle"),
    ("bird",      r"chick|\bhen\b|\bhens\b|rooster|cockerel|turkey|goose|geese|swan|songbird|\bbird|finch|wren(?!ch)|owl\b|owlet|heron|pelican|kingfisher|ostrich|condor|peacock|nightjar|raven|seedshot|sparrow|\broc\b|parrot|duck|\bcrow\b|eagle|penguin|flamingo|seagull|\bgull\b|pigeon|\bdove\b|stork|toucan|vulture|hawk|falcon|\brobin\b|\bemu\b|quail|pheasant|canary"),
    ("multileg",  r"spider|weaver|scorpion|beetle|scarab|isopod|mantis|\bant\b|warlord|hopper|grasshopper|cricket|snagclaw|crab|lobster|cockroach|tripod|octopod|octopus|strider|stilt|logcrawler|centipede|walker|acornback|cicada"),
    ("fish",      r"shark|puffer|\bgar\b|bogglet|seahorse|fish|\bray\b|barramundi|salmon|\btuna\b|trout|piranha|dolphin|whale|\borca\b|\bkoi\b"),
    ("serpent",   r"snake|serpent|cobra|sidewinder|worm|\beel\b|leech|vine|python|viper|anaconda|caterpillar"),
    ("humanoid",  r"boy|girl|\bman\b|woman|hero|father|grand|explorer|adventurer|shepherd|groom|scholar|woodsman|mayor|noble|captain|carpenter|baker|engineer|mechanic|trader|botanist|villager|townswoman|ranger|sage|knight|golem|titan|treant|ogre|scarecrow|marionette|spearling|warden|guardian|sentinel|imp\b|\bking\b|queen|\bape\b|guide"
                  r"|zombie|skeleton|undead|mummy|vampire|soldier|warrior|fighter|samurai|ninja|viking|pirate|\bmage\b|wizard|witch|sorcer|\bmonk\b|bandit|\bthief\b|assassin|gladiator|barbarian|paladin|peasant|farmer|merchant|blacksmith|doctor|nurse|police|astronaut|cowboy|\bchef\b|\belf\b|\bdwarf\b|\borc\b|goblin|\btroll\b|\bgnome\b|cyclops|minotaur|\bdemon\b|robot|android|cyborg|\bmech\b|human|\bperson\b|\bpeople\b|character|\bnpc\b|\bplayer\b|avatar|mannequin|\blady\b|\bguy\b|\bkid\b|\bchild\b|princess|\bprince\b|gorilla|chimp"),
    ("quadruped", r"horse|sheep|cow|fox|pup|kit\b|bloomkit|lamb|gloomhorn|claw|cat\b|lynx|llama|marmot|hound|jackal|addax|elephant|mammoth|moose|elk|stag|rhino|bison|bull|boar|hippo|badger|bear|sloth|ferret|possum|meerkat|shrew|mouse|prismouse|rat\b|reedrat|hamster|cloverkit|mole|hog|urchin|quill|quartzback|shardfang|turtle|mossling|lizard|gecko|monitor|salamander|skink|basilisk|devil|gemlotl|axolotl|crocodile|gravemaw|lion|crystalion|jerboa|dog|wolf|deer|goat|pig"
                  r"|jaguar|tiger|leopard|panther|cheetah|\bpuma\b|cougar|zebra|giraffe|camel|donkey|\bmule\b|pony|buffalo|\box\b|\byak\b|\bcalf\b|panda|raccoon|squirrel|rabbit|bunny|\bhare\b|otter|beaver|weasel|skunk|armadillo|hyena|coyote|kitten|frog|\btoad\b|tortoise|iguana|chameleon|alligator|unicorn|triceratops|stegosaur|brachiosaur|monkey|baboon|warg"),
    ("blob",      r"ball|geode|mimic|palm|cact|tumble|hourglass|pot\b|hexpot|bell|lantern|gourd|tulip|pod|chime|pitcher|totem|candle|wax|bottle|jar|mushroom|flower|bloom|lasher|willow|snail|puff"),
    # last, so that a creature made of a thing ("stone golem", "table spider") stays a creature
    ("prop",      r"table|chair|sofa|bench|\bbed\b|cabinet|shelf|bookshelf|drawer|desk|stool|barrel|crate|chest|\bbox\b|\bdoor|\bgate|house|church|tower|bridge|wall|fence|\bwell\b|statue|boulder|\brock|stone|sword|\baxe\b|hammer|shield|helmet|bazooka|rifle|pistol|\bgun\b|\blamp\b|wheel|tree|trunk|stump|\blog\b|plant|grass|fern|bush|crop|field|silo|toolbox|bucket|basket|\bcoin|amulet|idol|\bkey\b|engine|\bbus\b|\bvan\b|tank|\bship\b|\bboat\b|plane\b|helicopter|bicycle|motorcycle"),
]

# Arabic, matched word by word after folding (see _fold). The head noun comes first in
# Arabic, so the first known word decides: a "guard of the crystal" is a guard.
_AR = {
    "humanoid": "بطل بطله زومبي محارب محاربه جندي فارس فارسه حارس حارسه وصي رجل امراه سيده ولد بنت طفل طفله شخص شخصيه لاعب ساحر ساحره ملك ملكه امير اميره قرصان نينجا ساموراي هيكل عملاق غول مزارع فلاح تاجر قروي قرويه صياد روبوت مومياء سفاح مطارد مدرب طبيب شرطي مهندس حداد نجار راعي بدوي شيخ عجوز شاب فتاه انسان قزم قناص رامي مقاتل لص قاتل مستكشف غوريلا",
    "quadruped": "بقره خروف نعجه كبش ماعز عنزه تيس حصان خيل فرس مهر كلب جرو قط قطه هر هره اسد لبوه نمر ذئب ذيب ثعلب دب فيل جمل ناقه بعير غزال ظبي ايل حمار بغل ارنب فار فاره جرذ سلحفاه تمساح ضفدع ثور عجل جاموس وحيد زرافه خنزير قنفذ سنجاب سحليه ضب ورل فهد ضبع قرد باندا وشق راكون حرباء",
    "bird": "دجاجه دجاج فرخه ديك كتكوت بطه بط اوزه اوز وزه طاير طائر طير عصفور نسر صقر شاهين بومه غراب حمامه حمام ببغاء نعامه طاووس بطريق لقلق نورس بجعه هدهد حباري",
    "fish": "سمكه سمك اسماك قرش دولفين دلفين حوت تونه سلمون هامور",
    "serpent": "ثعبان افعي حيه كوبرا دوده يرقه",
    "multileg": "عنكبوت عقرب خنفساء خنفس نمله سلطعون سرطان اخطبوط صرصور جراده جراد كركند",
    "flyer": "فراشه نحله خفاش دبور ذبابه يعسوب عثه بعوضه",
    "winged": "تنين غريفين بيغاسوس عنقاء",
    "blob": "شبح هلام هلامي سلايم فطر زهره ورده صبار كره فانوس روح قنديل",
    "prop": "سياره عربه شاحنه باص حافله دبابه باب بوابه صندوق كرسي طاوله سرير كنبه خزانه رف برميل سيف درع خوذه رمح فاس مطرقه بندقيه مسدس بازوكه ماغنوم قناصه رصاصه بيت منزل قلعه برج جسر سور سياج جدار شجره صخره حجر بئر بير نافوره صومعه مستودع سوق حقل قبر شاهد تمثال عمود مصباح كنز عمله مفتاح تعويذه قاروره علبه عرش سفينه قارب طائره",
}
_AR_WORD = {w: cls for cls, words in _AR.items() for w in words.split()}

# Chinese, substring search, first match wins (an owl is written "cat-head-hawk", a
# crocodile "croc-fish", an octopus "eight-legged fish": the special ones come first)
_ZH = [
    ("bird",      "猫头鹰|鸡|鸭|鹅|鸟|鹰|乌鸦|孔雀|鸽|麻雀|鹦鹉"),
    ("multileg",  "蜘蛛|蝎|甲虫|蚂蚁|螃蟹|章鱼|蟑螂|蜈蚣"),
    ("flyer",     "蝴蝶|蜜蜂|蝙蝠|蜻蜓|飞蛾|黄蜂"),
    ("quadruped", "鳄鱼|河马|斑马|熊猫|松鼠|牛|羊|马|狗|猫|狮|虎|狼|狐|熊|象|鹿|猪|兔|鼠|龟|蛙|豹|驴|骆驼|蜥蜴|猴"),
    ("winged",    "龙|凤凰|狮鹫"),
    ("fish",      "鱼|鲨|鲸|海豚"),
    ("serpent",   "蛇|蟒|蠕虫"),
    ("humanoid",  "僵尸|士兵|战士|骑士|英雄|人物|角色|机器人|骷髅|巫师|法师|国王|女王|守卫|忍者|武士|海盗|村民|人形|男孩|女孩|男人|女人|农夫"),
    ("blob",      "史莱姆|幽灵|蘑菇|灯笼|仙人掌"),
    ("prop",      "汽车|卡车|马车|箱|门|椅|桌|剑|枪|房|塔|桥|树|石|桶|盾|灯"),
]

# creatures that get about by hopping
_HOP = re.compile(r"frog|\btoad\b|rabbit|bunny|\bhare\b|kangaroo|jerboa|ضفدع|ارنب|كنغر|蛙|兔|袋鼠")

_FIGURE = re.compile(r"statue|\bidol\b|totem|monument|sculpt|figurine|تمثال|صنم|نصب|像")

_MARKS = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u0640]")          # vowel signs and the stretching stroke
_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و"})


def _fold(word):
    """one Arabic word in its plainest spelling, without the article"""
    word = _MARKS.sub("", word).translate(_FOLD)
    for pre in ("وال", "بال", "لل", "ال"):
        if word.startswith(pre) and len(word) - len(pre) >= 2: return word[len(pre):]
    return word


def _arabic(text):
    for w in re.findall(r"[\u0600-\u06ff]+", text):
        w = _fold(w)
        cls = _AR_WORD.get(w) or _AR_WORD.get(w.replace("ئ", "ي"))
        if cls: return cls
    return None


def plain(text):
    """a file name as separate lower-case words: "Wood_Golem-02" -> "wood golem", "FireDragon" -> "fire dragon" """
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    return re.sub(r"\s+", " ", re.sub(r"[_\d]+|(?<=\s)-|-(?=\s)", " ", text)).strip().lower()


def classify_name(name, folder=""):
    """-> class name, or None when neither the name nor its folder says anything"""
    for raw in (name, folder):
        if not raw: continue
        s = plain(raw)
        br = [b for b in re.findall(r"\(([^)]*)\)", s) if b.strip() != "en"]
        if br: s = " ".join(br) + " " + s     # prefer the English name in brackets
        spaced = s.replace("-", " ")
        for cls, pat in _EN:
            if re.search(pat, s) or re.search(pat, spaced):
                return cls
        cls = _arabic(raw)
        if cls: return cls
        for cls, pat in _ZH:
            if re.search(pat, raw):
                return cls
    return None


def figure(name):
    """a thing that has the shape of somebody: a statue, an idol, a doll in a file of its own"""
    return bool(_FIGURE.search(plain(name)) or _FIGURE.search(" ".join(_fold(w) for w in re.findall(r"[\u0600-\u06ff]+", name))))


def hops(name):
    """does a creature of this name get about by hopping?"""
    return bool(_HOP.search(plain(name)) or _HOP.search(" ".join(_fold(w) for w in re.findall(r"[\u0600-\u06ff]+", name))))
