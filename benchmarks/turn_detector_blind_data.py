# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Brand-new blind end-of-turn test split for the VaaniStream turn detector.

This file was written BEFORE any turn-detector system (fixed timers, LiveKit,
VaaniStream v8, upgraded v1, upgraded v2) was run on it. Every utterance is new
wording that does not appear in the development split, the development extras,
or the Round 1 held-out test split. Do not tune any model on this split; it is
meant to be evaluated once.

Same schema as benchmarks/turn_detector_data.py:
  * False (hesitation, incomplete_clause, dictation) = speaker is mid-turn, WAIT.
  * True  (short_complete, complete)                = speaker finished, END FAST.
Each base utterance is expanded over the pause sweep (220, 450, 850, 1400 ms).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

PAUSE_SWEEP_MS = (220, 450, 850, 1400)
INCOMPLETE_CATEGORIES = ("hesitation", "incomplete_clause", "dictation")
COMPLETE_CATEGORIES = ("short_complete", "complete")


@dataclass(frozen=True)
class BaseUtterance:
    uid: str
    split: str
    language: str
    category: str
    text: str
    complete: bool
    punctuated: bool


# (language, category, text)
BLIND: list[tuple[str, str, str]] = [
    # ---------------- Hindi ----------------
    ("hindi", "hesitation", "customer care wale bol rahe the ki wo kya kehte hain"),
    ("hindi", "hesitation", "zara rukiye, main apna bill dhoondh raha hoon"),
    ("hindi", "hesitation", "दरअसल मुझे पूछना था कि उम्म"),
    ("hindi", "hesitation", "ek second, main laptop khol leta hoon"),
    ("hindi", "incomplete_clause", "meri beti ke college admission ke form ke liye"),
    ("hindi", "incomplete_clause", "agar aaj shaam tak bijli nahi aayi toh"),
    ("hindi", "incomplete_clause", "जो पार्सल मैंने पिछले हफ़्ते भेजा था वो"),
    ("hindi", "incomplete_clause", "main ye jaanna chahta hoon ki kya"),
    ("hindi", "incomplete_clause", "क्योंकि मेरी गाड़ी का इंश्योरेंस"),
    ("hindi", "dictation", "mera consumer number likhiye 6 2 9"),
    ("hindi", "dictation", "booking reference hai 8 1 4 7"),
    ("hindi", "dictation", "पैन कार्ड के आख़िरी अंक हैं 4 4"),
    ("hindi", "short_complete", "haan ji bilkul"),
    ("hindi", "short_complete", "रहने दीजिए"),
    ("hindi", "short_complete", "बस इतना ही पूछना था"),
    ("hindi", "complete", "मेरी गैस की बुकिंग कब तक डिलीवर होगी"),
    ("hindi", "complete", "kya main apna khata online band kar sakta hoon?"),
    ("hindi", "complete", "mujhe do logon ke liye khana order karna hai"),
    ("hindi", "complete", "meri scholarship ka paisa abhi tak kyon nahi aaya"),
    ("hindi", "complete", "कृपया मेरा नया पता दर्ज कर लीजिए"),
    ("hindi", "complete", "mere naam ka bijli connection kaat do"),
    ("hindi", "complete", "aaj doodh ka rate kya chal raha hai"),
    ("hindi", "complete", "मुझे अपने बेटे की फीस जमा करनी है।"),
    # ---------------- Hinglish ----------------
    ("hinglish", "hesitation", "so basically mera issue ye hai ki umm"),
    ("hinglish", "hesitation", "ek sec, main screenshot bhejta hoon"),
    ("hinglish", "hesitation", "I mean mujhe actually bolna tha ki like"),
    ("hinglish", "incomplete_clause", "kya aap check kar sakte ho ki meri EMI"),
    ("hinglish", "incomplete_clause", "I need to change the delivery slot to"),
    ("hinglish", "incomplete_clause", "agar mera SIM block ho gaya hai toh"),
    ("hinglish", "incomplete_clause", "mujhe apni sister ke account mein paise daalne hain aur"),
    ("hinglish", "dictation", "mera consumer ID hai 3 9 0 5"),
    ("hinglish", "dictation", "SMS wala OTP hai 2 6 4"),
    ("hinglish", "short_complete", "haan done"),
    ("hinglish", "short_complete", "nahi koi baat nahi"),
    ("hinglish", "short_complete", "ok thanks bye"),
    ("hinglish", "complete", "mera data pack kab khatam ho raha hai"),
    ("hinglish", "complete", "can you share the tracking link on WhatsApp?"),
    ("hinglish", "complete", "mujhe apna Netflix subscription band karna hai"),
    ("hinglish", "complete", "mera Swiggy order abhi tak kyon nahi pahuncha"),
    ("hinglish", "complete", "please mera address update kar dijiye"),
    ("hinglish", "complete", "kya meri EMI is month deduct hui hai"),
    # ---------------- Tamil ----------------
    ("tamil", "hesitation", "naan kekkanum nu nenaichen athu vandhu"),
    ("tamil", "hesitation", "konjam irunga, bill eduthuttu varen"),
    ("tamil", "hesitation", "எனக்கு தெரியணும் அதாவது வந்து"),
    ("tamil", "incomplete_clause", "enoda amma ku hospital la irundhu"),
    ("tamil", "incomplete_clause", "naan pothu order panna saapadu"),
    ("tamil", "incomplete_clause", "என் மகனோட பள்ளி கட்டணம் ஏன்னா"),
    ("tamil", "incomplete_clause", "gas booking panna vendum yen na"),
    ("tamil", "dictation", "enoda consumer number 5 1 8 3"),
    ("tamil", "dictation", "வந்த OTP 9 2 7"),
    ("tamil", "short_complete", "aama seri"),
    ("tamil", "short_complete", "பரவாயில்லை"),
    ("tamil", "short_complete", "podhum nandri"),
    ("tamil", "complete", "enoda gas cylinder innum deliver aagala yen"),
    ("tamil", "complete", "indha maasam current bill evlo aachu?"),
    ("tamil", "complete", "என் மகன் பள்ளி கட்டணம் கட்ட முடியுமா"),
    ("tamil", "complete", "enoda pazhaya complaint ah moodunga"),
    ("tamil", "complete", "ration card eppo ready aagum"),
    ("tamil", "complete", "naan pudhu SIM card vaanganum"),
    ("tamil", "complete", "என் சம்பளம் ஏன் இன்னும் வரவில்லை"),
    # ---------------- Telugu ----------------
    ("telugu", "hesitation", "naaku telusukovalani undi ante"),
    ("telugu", "hesitation", "konchem aagandi, bill theesukostanu"),
    ("telugu", "hesitation", "నాకు తెలుసుకోవాల్సింది అంటే ఆ"),
    ("telugu", "incomplete_clause", "maa amma hospital ki vellali kabatti"),
    ("telugu", "incomplete_clause", "nenu online lo order chesina bhojanam"),
    ("telugu", "incomplete_clause", "నా కొడుకు స్కూల్ ఫీజు ఎందుకంటే"),
    ("telugu", "incomplete_clause", "gas cylinder book cheyyali ante mundu"),
    ("telugu", "dictation", "naa consumer number 2 8 6 4"),
    ("telugu", "dictation", "వచ్చిన OTP 1 9 5"),
    ("telugu", "short_complete", "avunu andi"),
    ("telugu", "short_complete", "పర్లేదు"),
    ("telugu", "complete", "naa gas cylinder inka deliver avvaledu enduku"),
    ("telugu", "complete", "ee nela current bill entha ayyindi?"),
    ("telugu", "complete", "నా కొడుకు స్కూల్ ఫీజు కట్టొచ్చా"),
    ("telugu", "complete", "naa patha complaint ni close cheyandi"),
    ("telugu", "complete", "ration card eppudu ready avutundi"),
    ("telugu", "complete", "nenu kotha SIM card teesukovali"),
    # ---------------- Bengali ----------------
    ("bengali", "hesitation", "ami jante chaichhilam je mane"),
    ("bengali", "hesitation", "ektu opekkha korun, bill ta khunje nicchi"),
    ("bengali", "hesitation", "আসলে আমি জানতে চাই মানে"),
    ("bengali", "incomplete_clause", "amar meyer school er fee er jonno"),
    ("bengali", "incomplete_clause", "ami online e je khabar order korechhilam sheta"),
    ("bengali", "incomplete_clause", "আমার গ্যাস সিলিন্ডার এখনো আসেনি কারণ"),
    ("bengali", "incomplete_clause", "jodi aaj raat e current chole jay tahole"),
    ("bengali", "dictation", "amar consumer number 9 3 7 1"),
    ("bengali", "dictation", "OTP এসেছে 5 8 2"),
    ("bengali", "short_complete", "hyan thik achhe"),
    ("bengali", "short_complete", "থাক দরকার নেই"),
    ("bengali", "complete", "amar gas cylinder ekhono pouchhayni keno"),
    ("bengali", "complete", "ei masher current bill koto hoyechhe?"),
    ("bengali", "complete", "আমার মেয়ের স্কুলের ফি জমা দেওয়া যাবে"),
    ("bengali", "complete", "amar purono complaint ta bondho korun"),
    ("bengali", "complete", "ration card kobe toiri hobe"),
    ("bengali", "complete", "ami notun SIM nite chai"),
    # ---------------- Marathi ----------------
    ("marathi", "hesitation", "mala vicharaycha hota ki mhanje te"),
    ("marathi", "hesitation", "thoda thamba, bill shodhto"),
    ("marathi", "hesitation", "खरं तर मला विचारायचं होतं की"),
    ("marathi", "incomplete_clause", "mazhya mulichya shala shulka sathi"),
    ("marathi", "incomplete_clause", "mi online order kelela jevan"),
    ("marathi", "incomplete_clause", "माझा गॅस सिलिंडर अजून आला नाही कारण"),
    ("marathi", "incomplete_clause", "jar aaj ratri light geli tar"),
    ("marathi", "dictation", "maza consumer number 4 6 2 8"),
    ("marathi", "dictation", "आलेला OTP 7 3 1"),
    ("marathi", "short_complete", "ho nakki"),
    ("marathi", "short_complete", "राहू दे"),
    ("marathi", "complete", "maza gas cylinder ajun deliver zala nahi ka"),
    ("marathi", "complete", "ya mahinyacha light bill kiti aala?"),
    ("marathi", "complete", "माझ्या मुलीची शाळेची फी भरता येईल का"),
    ("marathi", "complete", "mazi juni takrar band kara"),
    ("marathi", "complete", "ration card kadhi tayar hoil"),
    ("marathi", "complete", "mala navin SIM card ghyaycha aahe"),
    # ---------------- Kannada ----------------
    ("kannada", "hesitation", "nanage tilkobekagittu andre"),
    ("kannada", "hesitation", "swalpa iri, bill huduktiddini"),
    ("kannada", "hesitation", "ನನಗೆ ತಿಳಿಯಬೇಕಾಗಿದ್ದು ಅಂದ್ರೆ"),
    ("kannada", "incomplete_clause", "nanna magala shaale shulka gaagi"),
    ("kannada", "incomplete_clause", "naanu online alli order madida oota"),
    ("kannada", "incomplete_clause", "ನನ್ನ ಗ್ಯಾಸ್ ಸಿಲಿಂಡರ್ ಇನ್ನೂ ಬಂದಿಲ್ಲ ಯಾಕಂದ್ರೆ"),
    ("kannada", "incomplete_clause", "ivattu raatri current hogidre"),
    ("kannada", "dictation", "nanna consumer number 8 5 3 7"),
    ("kannada", "dictation", "ಬಂದ OTP 2 4 6"),
    ("kannada", "short_complete", "houdu sari"),
    ("kannada", "short_complete", "ಪರವಾಗಿಲ್ಲ"),
    ("kannada", "complete", "nanna gas cylinder innu deliver aagilla yaake"),
    ("kannada", "complete", "ee tingala current bill eshtu aagide?"),
    ("kannada", "complete", "ನನ್ನ ಮಗಳ ಶಾಲಾ ಶುಲ್ಕ ಕಟ್ಟಬಹುದಾ"),
    ("kannada", "complete", "nanna hale complaint close maadi"),
    ("kannada", "complete", "ration card yaavaga ready aagutte"),
    ("kannada", "complete", "nanage hosa SIM card beku"),
    # ---------------- Malayalam ----------------
    ("malayalam", "hesitation", "enikku ariyan ullathu athayathu"),
    ("malayalam", "hesitation", "kurachu nilkku, bill edukkunnu"),
    ("malayalam", "hesitation", "എനിക്ക് അറിയേണ്ടത് അതായത്"),
    ("malayalam", "incomplete_clause", "ente molude school fees inu vendi"),
    ("malayalam", "incomplete_clause", "njan online il order cheytha bhakshanam"),
    ("malayalam", "incomplete_clause", "എന്റെ ഗ്യാസ് സിലിണ്ടർ ഇതുവരെ വന്നില്ല കാരണം"),
    ("malayalam", "incomplete_clause", "innu raathri current poyal"),
    ("malayalam", "dictation", "ente consumer number 7 2 9 5"),
    ("malayalam", "dictation", "വന്ന OTP 3 5 8"),
    ("malayalam", "short_complete", "athe sheri"),
    ("malayalam", "short_complete", "സാരമില്ല"),
    ("malayalam", "complete", "ente gas cylinder ithuvare deliver aayilla enthukondu"),
    ("malayalam", "complete", "ee maasathe current bill ethra aayi?"),
    ("malayalam", "complete", "എന്റെ മോളുടെ സ്കൂൾ ഫീസ് അടയ്ക്കാമോ"),
    ("malayalam", "complete", "ente pazhaya complaint close cheyyu"),
    ("malayalam", "complete", "ration card eppol ready aakum"),
    ("malayalam", "complete", "enikku puthiya SIM card venam"),
    # ---------------- Gujarati ----------------
    ("gujarati", "hesitation", "mare jaanvu hatu ke etle"),
    ("gujarati", "hesitation", "thodu thobho, bill shodhu chhu"),
    ("gujarati", "hesitation", "ખરેખર મારે જાણવું હતું કે"),
    ("gujarati", "incomplete_clause", "mari dikri ni school fee mate"),
    ("gujarati", "incomplete_clause", "me online order karelun jaman"),
    ("gujarati", "incomplete_clause", "મારો ગેસ સિલિન્ડર હજુ આવ્યો નથી કારણ કે"),
    ("gujarati", "incomplete_clause", "jo aaje raatre light jay to"),
    ("gujarati", "dictation", "maro consumer number 6 4 8 2"),
    ("gujarati", "dictation", "આવેલો OTP 1 6 9"),
    ("gujarati", "short_complete", "ha barabar"),
    ("gujarati", "short_complete", "રહેવા દો"),
    ("gujarati", "complete", "maro gas cylinder haju deliver thayo nathi kem"),
    ("gujarati", "complete", "aa mahina nu light bill ketlu aavyu?"),
    ("gujarati", "complete", "મારી દીકરીની સ્કૂલ ફી ભરી શકાય"),
    ("gujarati", "complete", "mari juni fariyad bandh karo"),
    ("gujarati", "complete", "ration card kyare taiyar thashe"),
    ("gujarati", "complete", "mare navu SIM card levu chhe"),
    # ---------------- Punjabi ----------------
    ("punjabi", "hesitation", "main jaanna si ki matlab"),
    ("punjabi", "hesitation", "thoda ruko, bill labh reha haan"),
    ("punjabi", "hesitation", "ਅਸਲ ਵਿੱਚ ਮੈਂ ਜਾਣਨਾ ਸੀ ਕਿ"),
    ("punjabi", "incomplete_clause", "meri dhi di school fees layi"),
    ("punjabi", "incomplete_clause", "main jo khana online order kita si oh"),
    ("punjabi", "incomplete_clause", "ਮੇਰਾ ਗੈਸ ਸਿਲੰਡਰ ਹਾਲੇ ਨਹੀਂ ਆਇਆ ਕਿਉਂਕਿ"),
    ("punjabi", "incomplete_clause", "je ajj raat bijli chali gayi taan"),
    ("punjabi", "dictation", "mera consumer number 5 7 3 9"),
    ("punjabi", "dictation", "ਆਇਆ OTP 8 6 4"),
    ("punjabi", "short_complete", "haanji theek aa"),
    ("punjabi", "short_complete", "ਰਹਿਣ ਦਿਓ"),
    ("punjabi", "complete", "mera gas cylinder hale deliver nahi hoya kyun"),
    ("punjabi", "complete", "is mahine da bijli bill kinna aaya?"),
    ("punjabi", "complete", "ਮੇਰੀ ਧੀ ਦੀ ਸਕੂਲ ਫੀਸ ਜਮ੍ਹਾਂ ਹੋ ਸਕਦੀ ਹੈ"),
    ("punjabi", "complete", "meri purani shikayat band karo"),
    ("punjabi", "complete", "ration card kadon taiyar hovega"),
    ("punjabi", "complete", "mainu nava SIM card laina hai"),
    # ---------------- Indian English ----------------
    ("indian_english", "hesitation", "so the issue I am facing is uh"),
    ("indian_english", "hesitation", "one moment, let me find my bill"),
    ("indian_english", "hesitation", "basically what I wanted to ask is like"),
    ("indian_english", "incomplete_clause", "I need to pay my daughter's school fees for"),
    ("indian_english", "incomplete_clause", "could you tell me whether the gas cylinder"),
    ("indian_english", "incomplete_clause", "the delivery was delayed because"),
    ("indian_english", "incomplete_clause", "please link my new SIM card with"),
    ("indian_english", "dictation", "my consumer number is 4 8 2 6"),
    ("indian_english", "dictation", "the OTP from the message is 7 1"),
    ("indian_english", "short_complete", "yes that works"),
    ("indian_english", "short_complete", "no worries"),
    ("indian_english", "complete", "why is my gas cylinder still not delivered"),
    ("indian_english", "complete", "can you close my old complaint please?"),
    ("indian_english", "complete", "I need to book a cab for tomorrow morning"),
    ("indian_english", "complete", "please share the electricity bill for this month"),
    ("indian_english", "complete", "when will my ration card be ready"),
    ("indian_english", "complete", "how much is the school fee for class five"),
]


def _punctuated(text: str) -> bool:
    return text.rstrip().endswith((".", "?", "!", "।", "॥"))


def blind_utterances() -> list[BaseUtterance]:
    out: list[BaseUtterance] = []
    for index, (language, category, text) in enumerate(BLIND):
        out.append(
            BaseUtterance(
                uid=f"blind-{index:03d}",
                split="blind",
                language=language,
                category=category,
                text=text,
                complete=category in COMPLETE_CATEGORIES,
                punctuated=_punctuated(text),
            )
        )
    return out


def blind_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for base in blind_utterances():
        for pause in PAUSE_SWEEP_MS:
            row = asdict(base)
            row["pause_ms"] = pause
            row["case_id"] = f"{base.uid}-p{pause}"
            cases.append(row)
    return cases
