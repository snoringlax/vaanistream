# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Second brand-new blind end-of-turn split.

The first blind split (benchmarks/turn_detector_blind_data.py) was evaluated
once with turn detector v2. After that evaluation, v2 was revised using the
errors seen on that first blind split, so the first split is no longer an
untouched test for the revised detector (called v2.1 below).

This second split was written BEFORE the revised detector, or any other
system, was run on it. Its wording uses different situations (travel,
banking, exams, deliveries, utilities) from the development data and from
the first blind split.
"""

from __future__ import annotations

from benchmarks.turn_detector_blind_data import (
    COMPLETE_CATEGORIES,
    PAUSE_SWEEP_MS,
    BaseUtterance,
)

BLIND2: list[tuple[str, str, str]] = [
    # Hindi
    ("hindi", "hesitation", "ek minute, main passbook nikaal raha hoon"),
    ("hindi", "hesitation", "मुझे कहना था कि मतलब वो"),
    ("hindi", "hesitation", "zara rukiye, main details check karta hoon"),
    ("hindi", "incomplete_clause", "mujhe apne bhai ke khate mein paise"),
    ("hindi", "incomplete_clause", "agar mera exam form reject ho gaya toh"),
    ("hindi", "incomplete_clause", "जो किताब मैंने ऑनलाइन मँगवाई थी वो"),
    ("hindi", "incomplete_clause", "main poochna chahta hoon ki kya"),
    ("hindi", "dictation", "mera bijli consumer number hai 3 6 1 8"),
    ("hindi", "dictation", "OTP likh lijiye 4 7"),
    ("hindi", "short_complete", "जी बस इतना ही पूछना था"),
    ("hindi", "short_complete", "कोई बात नहीं"),
    ("hindi", "complete", "मेरी ट्रेन का प्लेटफॉर्म नंबर क्या है"),
    ("hindi", "complete", "मेरा एडमिट कार्ड अभी तक क्यों नहीं आया"),
    ("hindi", "complete", "kripya mera mobile number badal dijiye"),
    ("hindi", "complete", "kya main apni EMI ki date badal sakta hoon?"),
    ("hindi", "complete", "mujhe naya cheque book mangwana hai"),
    ("hindi", "complete", "bijli ka connection transfer kar do"),
    # Hinglish
    ("hinglish", "hesitation", "ek sec, main app khol ke dekhta hoon"),
    ("hinglish", "hesitation", "basically mera question ye hai ki umm"),
    ("hinglish", "incomplete_clause", "kya aap bata sakte ho ki meri flight"),
    ("hinglish", "incomplete_clause", "I want to change my exam centre to"),
    ("hinglish", "incomplete_clause", "agar mera refund initiate nahi hua toh"),
    ("hinglish", "dictation", "mera application number hai 5 5 2 9"),
    ("hinglish", "short_complete", "haan koi baat nahi"),
    ("hinglish", "short_complete", "ok done thanks"),
    ("hinglish", "complete", "mera Amazon order abhi tak kyon nahi aaya"),
    ("hinglish", "complete", "please mera admit card download karwa do"),
    ("hinglish", "complete", "can you check my train PNR status?"),
    ("hinglish", "complete", "mujhe apna credit card limit badhana hai"),
    ("hinglish", "complete", "kya meri flight kal subah hai ya nahi"),
    # Tamil
    ("tamil", "hesitation", "oru nimisham, passbook eduthuttu varen"),
    ("tamil", "hesitation", "நான் கேட்க நினைச்சது வந்து"),
    ("tamil", "incomplete_clause", "enoda thambi ku college fees ku"),
    ("tamil", "incomplete_clause", "naan online la vaangina pudhu book"),
    ("tamil", "incomplete_clause", "exam form reject aachu yen na"),
    ("tamil", "dictation", "enoda application number 6 2 8 1"),
    ("tamil", "short_complete", "seri nandri"),
    ("tamil", "short_complete", "பரவால்ல"),
    ("tamil", "complete", "enoda admit card innum varala yen"),
    ("tamil", "complete", "என் தம்பி காலேஜ் கட்டணம் கட்ட முடியுமா"),
    ("tamil", "complete", "enoda pazhaya number ah maathunga"),
    ("tamil", "complete", "train ticket eppo confirm aagum"),
    ("tamil", "complete", "என் ரயில் எந்த பிளாட்பாரத்தில் வரும்"),
    # Telugu
    ("telugu", "hesitation", "okka nimisham, passbook teesukostanu"),
    ("telugu", "hesitation", "నేను అడగాలనుకున్న ప్రశ్న అంటే"),
    ("telugu", "incomplete_clause", "maa tammudi college fees kosam"),
    ("telugu", "incomplete_clause", "nenu online lo konna kotha pustakam"),
    ("telugu", "incomplete_clause", "exam form reject ayyindi kabatti"),
    ("telugu", "dictation", "naa application number 4 9 3 7"),
    ("telugu", "short_complete", "sare dhanyavadalu"),
    ("telugu", "complete", "naa admit card inka raaledu enduku"),
    ("telugu", "complete", "నా తమ్ముడి కాలేజ్ ఫీజు కట్టొచ్చా"),
    ("telugu", "complete", "naa patha number ni marchandi"),
    ("telugu", "complete", "train ticket eppudu confirm avutundi"),
    ("telugu", "complete", "naa railu ee platform lo vastundi"),
    # Bengali
    ("bengali", "hesitation", "ektu opekkha korun, passbook ta anchhi"),
    ("bengali", "hesitation", "আমি জিজ্ঞেস করতে চাই মানে"),
    ("bengali", "incomplete_clause", "amar bhai er college fee er jonno"),
    ("bengali", "incomplete_clause", "ami online theke je boi ta enechhi sheta"),
    ("bengali", "incomplete_clause", "exam form reject hoyechhe karon"),
    ("bengali", "dictation", "amar application number 8 1 6 2"),
    ("bengali", "short_complete", "thik achhe dhonnobad"),
    ("bengali", "complete", "amar admit card ekhono aseni keno"),
    ("bengali", "complete", "আমার ভাইয়ের কলেজের ফি জমা দেওয়া যাবে"),
    ("bengali", "complete", "amar purono number ta bodle din"),
    ("bengali", "complete", "train ticket kobe confirm hobe"),
    ("bengali", "complete", "amar train kon platform e ashbe"),
    # Marathi
    ("marathi", "hesitation", "thoda thamba, passbook kadhto"),
    ("marathi", "hesitation", "मला विचारायचं होतं की म्हणजे"),
    ("marathi", "incomplete_clause", "mazhya bhavachya college shulka sathi"),
    ("marathi", "incomplete_clause", "mi online ghetlela navin pustak"),
    ("marathi", "incomplete_clause", "exam form reject zala karan"),
    ("marathi", "dictation", "maza application number 2 7 5 9"),
    ("marathi", "short_complete", "ho dhanyavad"),
    ("marathi", "complete", "maza admit card ajun aala nahi ka"),
    ("marathi", "complete", "माझ्या भावाची कॉलेज फी भरता येईल का"),
    ("marathi", "complete", "maza juna number badla"),
    ("marathi", "complete", "train ticket kadhi confirm hoil"),
    ("marathi", "complete", "mazi train kontya platform var yeil"),
    # Kannada
    ("kannada", "hesitation", "swalpa iri, passbook tegitini"),
    ("kannada", "hesitation", "ನಾನು ಕೇಳಬೇಕಾದ ಪ್ರಶ್ನೆ ಅಂದ್ರೆ"),
    ("kannada", "incomplete_clause", "nanna tammana college shulka gaagi"),
    ("kannada", "incomplete_clause", "naanu online alli tegedukonda hosa pustaka"),
    ("kannada", "incomplete_clause", "exam form reject aagide yaakandre"),
    ("kannada", "dictation", "nanna application number 9 4 2 6"),
    ("kannada", "short_complete", "sari dhanyavada"),
    ("kannada", "complete", "nanna admit card innu baralilla yaake"),
    ("kannada", "complete", "ನನ್ನ ತಮ್ಮನ ಕಾಲೇಜು ಶುಲ್ಕ ಕಟ್ಟಬಹುದಾ"),
    ("kannada", "complete", "nanna hale number badalisi"),
    ("kannada", "complete", "train ticket yaavaga confirm aagutte"),
    ("kannada", "complete", "nanna railu yaava platform ge barutte"),
    # Malayalam
    ("malayalam", "hesitation", "kurachu nilkku, passbook edukkatte"),
    ("malayalam", "hesitation", "എനിക്ക് ചോദിക്കാനുള്ള ചോദ്യം അതായത്"),
    ("malayalam", "incomplete_clause", "ente aniyande college fees inu vendi"),
    ("malayalam", "incomplete_clause", "njan online il vangia puthiya pusthakam"),
    ("malayalam", "incomplete_clause", "exam form reject aayi kaaranam"),
    ("malayalam", "dictation", "ente application number 3 8 1 5"),
    ("malayalam", "short_complete", "sheri nandi"),
    ("malayalam", "complete", "ente admit card ithuvare vannilla enthukondu"),
    ("malayalam", "complete", "എന്റെ അനിയന്റെ കോളേജ് ഫീസ് അടയ്ക്കാമോ"),
    ("malayalam", "complete", "ente pazhaya number mattu"),
    ("malayalam", "complete", "train ticket eppol confirm aakum"),
    ("malayalam", "complete", "ente train ethu platform il varum"),
    # Gujarati
    ("gujarati", "hesitation", "thodu thobho, passbook kadhu chhu"),
    ("gujarati", "hesitation", "મારે પૂછવો હતો પ્રશ્ન એટલે"),
    ("gujarati", "incomplete_clause", "mara bhai ni college fee mate"),
    ("gujarati", "incomplete_clause", "me online lidhelun navu pustak"),
    ("gujarati", "incomplete_clause", "exam form reject thayu karan ke"),
    ("gujarati", "dictation", "maro application number 7 3 9 1"),
    ("gujarati", "short_complete", "barabar aabhar"),
    ("gujarati", "complete", "maru admit card haju aavyu nathi kem"),
    ("gujarati", "complete", "મારા ભાઈની કોલેજ ફી ભરી શકાય"),
    ("gujarati", "complete", "maro juno number badlo"),
    ("gujarati", "complete", "train ticket kyare confirm thashe"),
    ("gujarati", "complete", "mari train kaya platform par aavse"),
    # Punjabi
    ("punjabi", "hesitation", "thoda ruko, passbook kadh reha haan"),
    ("punjabi", "hesitation", "ਮੈਂ ਪੁੱਛਣਾ ਚਾਹੁੰਦਾ ਸੀ ਕਿ ਮਤਲਬ"),
    ("punjabi", "incomplete_clause", "mere bhra di college fees layi"),
    ("punjabi", "incomplete_clause", "main jo navi kitab online lai si oh"),
    ("punjabi", "incomplete_clause", "exam form reject ho gaya kyunki"),
    ("punjabi", "dictation", "mera application number 6 8 2 4"),
    ("punjabi", "short_complete", "theek aa dhanvaad"),
    ("punjabi", "complete", "mera admit card hale nahi aaya kyun"),
    ("punjabi", "complete", "ਮੇਰੇ ਭਰਾ ਦੀ ਕਾਲਜ ਫੀਸ ਜਮ੍ਹਾਂ ਹੋ ਸਕਦੀ ਹੈ"),
    ("punjabi", "complete", "mera purana number badlo"),
    ("punjabi", "complete", "train ticket kadon confirm hovegi"),
    ("punjabi", "complete", "meri train kihde platform te aavegi"),
    # Indian English
    ("indian_english", "hesitation", "one moment, let me open my passbook"),
    ("indian_english", "hesitation", "basically the question I have is uh"),
    ("indian_english", "incomplete_clause", "I need to pay my brother's college fees for"),
    ("indian_english", "incomplete_clause", "could you tell me whether the admit card"),
    ("indian_english", "incomplete_clause", "my exam form was rejected because"),
    ("indian_english", "dictation", "my application number is 5 1 7 3"),
    ("indian_english", "short_complete", "okay thank you"),
    ("indian_english", "complete", "why has my admit card still not arrived"),
    ("indian_english", "complete", "can you change my registered mobile number?"),
    ("indian_english", "complete", "please tell me the platform number for my train"),
    ("indian_english", "complete", "I want to increase my credit card limit"),
    ("indian_english", "complete", "when will my train ticket be confirmed"),
]


def blind2_utterances() -> list[BaseUtterance]:
    out: list[BaseUtterance] = []
    for index, (language, category, text) in enumerate(BLIND2):
        out.append(
            BaseUtterance(
                uid=f"blind2-{index:03d}",
                split="blind2",
                language=language,
                category=category,
                text=text,
                complete=category in COMPLETE_CATEGORIES,
                punctuated=text.rstrip().endswith((".", "?", "!", "।", "॥")),
            )
        )
    return out


def blind2_cases() -> list[dict]:
    from dataclasses import asdict

    cases = []
    for base in blind2_utterances():
        for pause in PAUSE_SWEEP_MS:
            row = asdict(base)
            row["pause_ms"] = pause
            row["case_id"] = f"{base.uid}-p{pause}"
            cases.append(row)
    return cases
