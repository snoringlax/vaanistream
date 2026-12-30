# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Indic + code-switched streaming speech chunker benchmark.

Simulates token-by-token language model streaming at 25-40 ms per token and
compares:
  * Industry standard A: sentence chunker (wait for . ? ! ।)
  * Industry standard B: fixed 6-word chunker
  * VaaniStream v8 AdaptiveChunker
  * VaaniStream upgraded Indic prosody-aware streaming chunker

Usage:
  python -m benchmarks.chunker_bench --out results/chunker_bench.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any, Callable

from vaanistream.chunker import AdaptiveChunker
from vaanistream.prosody_chunker import FixedWordChunker, ProsodyChunker, SentenceChunker

# Assistant replies. Each item: (language, text)
REPLIES: list[tuple[str, str]] = [
    ("hindi", "नमस्ते! आपका ऑर्डर कल शाम तक पहुँच जाएगा। क्या मैं डिलीवरी का पता बदल दूँ?"),
    ("hindi", "आपके खाते में ₹1,250.50 बचे हैं। अगली किस्त 5:30 PM पर कटेगी।"),
    ("hindi", "डॉ. शर्मा से अपॉइंटमेंट सोमवार सुबह 10:15 बजे है। कृपया 10 मिनट पहले पहुँचें।"),
    ("hindi", "मैंने आपकी शिकायत दर्ज कर ली है, और शिकायत संख्या 48291 है। हमारी टीम 24 घंटे में संपर्क करेगी।"),
    ("hindi", "जी हाँ, आपका रिफंड शुरू हो गया है। यह 3 से 5 कार्य दिवसों में आपके खाते में आ जाएगा।"),
    ("hindi", "आपका बिजली बिल ₹2,340 है, और अंतिम तिथि 15 जनवरी है। आप इसे ऐप से भर सकते हैं।"),
    ("hindi", "कृपया अपना पंजीकृत मोबाइल नंबर बताइए। मैं आपको एक सत्यापन कोड भेज रहा हूँ।"),
    ("hindi", "आपकी ट्रेन 12951 आज 40 मिनट देरी से चल रही है। प्लेटफॉर्म नंबर 4 पर आएगी।"),
    ("hindi", "मैं समझ सकता हूँ कि यह परेशान करने वाला है। मैं अभी आपकी बुकिंग की स्थिति जाँचता हूँ।"),
    ("hindi", "आपका नया पता दर्ज हो गया है। अगला ऑर्डर इसी पते पर भेजा जाएगा।"),
    ("hindi", "ऑफर की जानकारी www.example.in/offers पर मिलेगी। कूपन कोड SAVE20 है।"),
    ("hindi", "आपकी शिकायत बंद कर दी गई है। अगर समस्या फिर आए, तो हमें दोबारा बताइए।"),
    ("hinglish", "Sure, aapka order kal tak deliver ho jayega. Aap tracking link WhatsApp pe check kar sakte ho."),
    ("hinglish", "Aapke account mein ₹1,250.50 balance hai, aur next EMI 5:30 PM pe deduct hogi."),
    ("hinglish", "Dr. Sharma ka appointment Monday 10:15 AM pe confirm hai. Please thoda pehle pahunch jaiye."),
    ("hinglish", "Maine aapki complaint register kar di hai, complaint ID 48291 hai. Team 24 hours mein call karegi."),
    ("hinglish", "Haan bilkul, refund initiate ho gaya hai. 3 to 5 working days mein account mein aa jayega."),
    ("hinglish", "Aapka electricity bill ₹2,340 hai aur due date 15 January hai. Aap app se pay kar sakte ho."),
    ("hinglish", "Please apna registered mobile number bataiye, main ek OTP bhej raha hoon."),
    ("hinglish", "Aapki train 12951 aaj 40 minutes late hai, aur platform number 4 pe aayegi."),
    ("hinglish", "Samajh sakta hoon ki yeh frustrating hai. Main abhi booking status check karta hoon."),
    ("hinglish", "Naya address save ho gaya hai. Next order isi address pe jayega."),
    ("hinglish", "Offer details https://example.in/offers pe milenge. Coupon code SAVE20 use kariye."),
    ("hinglish", "Theek hai, maine subscription cancel kar diya hai. Koi aur help chahiye?"),
    ("tamil", "வணக்கம்! உங்கள் ஆர்டர் நாளை மாலைக்குள் வந்துவிடும். டெலிவரி முகவரியை மாற்ற வேண்டுமா?"),
    ("tamil", "உங்கள் கணக்கில் ₹1,250.50 உள்ளது. அடுத்த தவணை 5:30 PM க்கு பிடிக்கப்படும்."),
    ("tamil", "Dr. Sharma உடனான சந்திப்பு திங்கள் காலை 10:15 மணிக்கு உள்ளது. 10 நிமிடம் முன் வரவும்."),
    ("tamil", "உங்கள் புகாரை பதிவு செய்துவிட்டேன், புகார் எண் 48291. எங்கள் குழு 24 மணி நேரத்தில் தொடர்பு கொள்ளும்."),
    ("tamil", "ஆம், உங்கள் பணத்திரும்பம் தொடங்கிவிட்டது. 3 முதல் 5 வேலை நாட்களில் கணக்கில் வரும்."),
    ("tamil", "உங்கள் மின் கட்டணம் ₹2,340, கடைசி தேதி ஜனவரி 15. நீங்கள் செயலியில் செலுத்தலாம்."),
    ("tamil", "தயவுசெய்து பதிவு செய்த மொபைல் எண்ணை சொல்லுங்கள். நான் சரிபார்ப்பு குறியீடு அனுப்புகிறேன்."),
    ("tamil", "உங்கள் ரயில் 12951 இன்று 40 நிமிடம் தாமதமாக உள்ளது. நடைமேடை எண் 4 இல் வரும்."),
    ("tamil", "இது எரிச்சலூட்டுவதை புரிந்துகொள்கிறேன். இப்போது உங்கள் முன்பதிவு நிலையை பார்க்கிறேன்."),
    ("tamil", "புதிய முகவரி சேமிக்கப்பட்டது. அடுத்த ஆர்டர் இந்த முகவரிக்கே அனுப்பப்படும்."),
    ("telugu", "నమస్కారం! మీ ఆర్డర్ రేపు సాయంత్రానికి చేరుతుంది. డెలివరీ చిరునామా మార్చాలా?"),
    ("telugu", "మీ ఖాతాలో ₹1,250.50 ఉంది. తదుపరి వాయిదా 5:30 PM కి కట్ అవుతుంది."),
    ("telugu", "Dr. Sharma తో అపాయింట్‌మెంట్ సోమవారం ఉదయం 10:15 కి ఉంది. 10 నిమిషాల ముందు రండి."),
    ("telugu", "మీ ఫిర్యాదు నమోదు చేశాను, ఫిర్యాదు సంఖ్య 48291. మా బృందం 24 గంటల్లో సంప్రదిస్తుంది."),
    ("telugu", "అవును, మీ రీఫండ్ ప్రారంభమైంది. 3 నుంచి 5 పని దినాల్లో ఖాతాలోకి వస్తుంది."),
    ("telugu", "మీ కరెంట్ బిల్లు ₹2,340, చివరి తేదీ జనవరి 15. మీరు యాప్‌లో చెల్లించవచ్చు."),
    ("telugu", "దయచేసి మీ రిజిస్టర్డ్ మొబైల్ నంబర్ చెప్పండి. నేను ధృవీకరణ కోడ్ పంపుతున్నాను."),
    ("telugu", "మీ రైలు 12951 ఈరోజు 40 నిమిషాలు ఆలస్యంగా ఉంది. ప్లాట్‌ఫారమ్ 4 కి వస్తుంది."),
    ("telugu", "ఇది ఇబ్బందిగా ఉందని అర్థం చేసుకుంటున్నాను. ఇప్పుడు మీ బుకింగ్ స్థితి చూస్తున్నాను."),
    ("telugu", "కొత్త చిరునామా సేవ్ అయింది. తదుపరి ఆర్డర్ ఈ చిరునామాకే వెళ్తుంది."),
    ("bengali", "নমস্কার! আপনার অর্ডার আগামীকাল সন্ধ্যার মধ্যে পৌঁছে যাবে। ডেলিভারির ঠিকানা বদলাব?"),
    ("bengali", "আপনার অ্যাকাউন্টে ₹1,250.50 আছে। পরের কিস্তি 5:30 PM এ কাটা হবে।"),
    ("bengali", "Dr. Sharma এর অ্যাপয়েন্টমেন্ট সোমবার সকাল 10:15 টায়। 10 মিনিট আগে পৌঁছাবেন।"),
    ("bengali", "আপনার অভিযোগ নথিভুক্ত করেছি, অভিযোগ নম্বর 48291। আমাদের দল 24 ঘণ্টায় যোগাযোগ করবে।"),
    ("bengali", "হ্যাঁ, আপনার রিফান্ড শুরু হয়েছে। 3 থেকে 5 কর্মদিবসে অ্যাকাউন্টে চলে আসবে।"),
    ("bengali", "আপনার বিদ্যুৎ বিল ₹2,340, শেষ তারিখ 15 জানুয়ারি। আপনি অ্যাপ থেকে দিতে পারেন।"),
    ("bengali", "দয়া করে আপনার নিবন্ধিত মোবাইল নম্বর বলুন। আমি একটি যাচাই কোড পাঠাচ্ছি।"),
    ("bengali", "আপনার ট্রেন 12951 আজ 40 মিনিট দেরিতে চলছে। প্ল্যাটফর্ম 4 এ আসবে।"),
    ("bengali", "বুঝতে পারছি এটা বিরক্তিকর। আমি এখনই আপনার বুকিংয়ের অবস্থা দেখছি।"),
    ("bengali", "নতুন ঠিকানা সংরক্ষিত হয়েছে। পরের অর্ডার এই ঠিকানাতেই যাবে।"),
    ("marathi", "नमस्कार! तुमची ऑर्डर उद्या संध्याकाळपर्यंत पोहोचेल. डिलिव्हरीचा पत्ता बदलायचा आहे का?"),
    ("marathi", "तुमच्या खात्यात ₹1,250.50 शिल्लक आहेत. पुढचा हप्ता 5:30 PM ला कापला जाईल."),
    ("marathi", "Dr. Sharma यांची भेट सोमवार सकाळी 10:15 वाजता आहे. 10 मिनिटे आधी या."),
    ("marathi", "तुमची तक्रार नोंदवली आहे, तक्रार क्रमांक 48291. आमची टीम 24 तासांत संपर्क करेल."),
    ("marathi", "हो, तुमचा परतावा सुरू झाला आहे. 3 ते 5 कामकाजाच्या दिवसांत खात्यात येईल."),
    ("marathi", "तुमचे वीज बिल ₹2,340 आहे आणि अंतिम तारीख 15 जानेवारी आहे. तुम्ही ॲपवरून भरू शकता."),
    ("marathi", "कृपया तुमचा नोंदणीकृत मोबाइल क्रमांक सांगा. मी पडताळणी कोड पाठवत आहे."),
    ("marathi", "तुमची ट्रेन 12951 आज 40 मिनिटे उशिरा आहे. ती फलाट क्रमांक 4 वर येईल."),
    ("marathi", "हे त्रासदायक आहे हे मला समजते. मी आत्ता तुमच्या बुकिंगची स्थिती तपासतो."),
    ("marathi", "नवीन पत्ता जतन झाला आहे. पुढची ऑर्डर याच पत्त्यावर पाठवली जाईल."),
    ("kannada", "ನಮಸ್ಕಾರ! ನಿಮ್ಮ ಆರ್ಡರ್ ನಾಳೆ ಸಂಜೆಯೊಳಗೆ ತಲುಪುತ್ತದೆ. ವಿತರಣಾ ವಿಳಾಸ ಬದಲಾಯಿಸಬೇಕೆ?"),
    ("kannada", "ನಿಮ್ಮ ಖಾತೆಯಲ್ಲಿ ₹1,250.50 ಇದೆ. ಮುಂದಿನ ಕಂತು 5:30 PM ಗೆ ಕಡಿತವಾಗುತ್ತದೆ."),
    ("kannada", "Dr. Sharma ಅವರ ಭೇಟಿ ಸೋಮವಾರ ಬೆಳಗ್ಗೆ 10:15 ಕ್ಕೆ ಇದೆ. 10 ನಿಮಿಷ ಮುಂಚೆ ಬನ್ನಿ."),
    ("kannada", "ನಿಮ್ಮ ದೂರನ್ನು ದಾಖಲಿಸಿದ್ದೇನೆ, ದೂರು ಸಂಖ್ಯೆ 48291. ನಮ್ಮ ತಂಡ 24 ಗಂಟೆಯಲ್ಲಿ ಸಂಪರ್ಕಿಸುತ್ತದೆ."),
    ("kannada", "ಹೌದು, ನಿಮ್ಮ ಮರುಪಾವತಿ ಪ್ರಾರಂಭವಾಗಿದೆ. 3 ರಿಂದ 5 ಕೆಲಸದ ದಿನಗಳಲ್ಲಿ ಖಾತೆಗೆ ಬರುತ್ತದೆ."),
    ("kannada", "ನಿಮ್ಮ ವಿದ್ಯುತ್ ಬಿಲ್ ₹2,340, ಕೊನೆಯ ದಿನಾಂಕ ಜನವರಿ 15. ನೀವು ಆಪ್‌ನಲ್ಲಿ ಪಾವತಿಸಬಹುದು."),
    ("kannada", "ದಯವಿಟ್ಟು ನಿಮ್ಮ ನೋಂದಾಯಿತ ಮೊಬೈಲ್ ಸಂಖ್ಯೆ ಹೇಳಿ. ನಾನು ಪರಿಶೀಲನಾ ಕೋಡ್ ಕಳುಹಿಸುತ್ತಿದ್ದೇನೆ."),
    ("kannada", "ನಿಮ್ಮ ರೈಲು 12951 ಇಂದು 40 ನಿಮಿಷ ತಡವಾಗಿದೆ. ಪ್ಲಾಟ್‌ಫಾರ್ಮ್ 4 ಕ್ಕೆ ಬರುತ್ತದೆ."),
    ("kannada", "ಇದು ಕಿರಿಕಿರಿ ಎಂದು ಅರ್ಥಮಾಡಿಕೊಳ್ಳುತ್ತೇನೆ. ಈಗ ನಿಮ್ಮ ಬುಕಿಂಗ್ ಸ್ಥಿತಿ ನೋಡುತ್ತಿದ್ದೇನೆ."),
    ("kannada", "ಹೊಸ ವಿಳಾಸ ಉಳಿಸಲಾಗಿದೆ. ಮುಂದಿನ ಆರ್ಡರ್ ಈ ವಿಳಾಸಕ್ಕೇ ಹೋಗುತ್ತದೆ."),
    ("malayalam", "നമസ്കാരം! നിങ്ങളുടെ ഓർഡർ നാളെ വൈകുന്നേരത്തോടെ എത്തും. ഡെലിവറി വിലാസം മാറ്റണോ?"),
    ("malayalam", "നിങ്ങളുടെ അക്കൗണ്ടിൽ ₹1,250.50 ഉണ്ട്. അടുത്ത തവണ 5:30 PM ന് ഈടാക്കും."),
    ("malayalam", "Dr. Sharma യുമായുള്ള കൂടിക്കാഴ്ച തിങ്കൾ രാവിലെ 10:15 ന് ആണ്. 10 മിനിറ്റ് മുമ്പ് എത്തുക."),
    ("malayalam", "നിങ്ങളുടെ പരാതി രേഖപ്പെടുത്തി, പരാതി നമ്പർ 48291. ഞങ്ങളുടെ ടീം 24 മണിക്കൂറിനകം ബന്ധപ്പെടും."),
    ("malayalam", "അതെ, നിങ്ങളുടെ റീഫണ്ട് തുടങ്ങി. 3 മുതൽ 5 പ്രവൃത്തി ദിവസത്തിനകം അക്കൗണ്ടിൽ എത്തും."),
    ("malayalam", "നിങ്ങളുടെ വൈദ്യുതി ബിൽ ₹2,340 ആണ്, അവസാന തീയതി ജനുവരി 15. ആപ്പിൽ അടയ്ക്കാം."),
    ("malayalam", "ദയവായി രജിസ്റ്റർ ചെയ്ത മൊബൈൽ നമ്പർ പറയൂ. ഞാൻ ഒരു സ്ഥിരീകരണ കോഡ് അയക്കുന്നു."),
    ("malayalam", "നിങ്ങളുടെ ട്രെയിൻ 12951 ഇന്ന് 40 മിനിറ്റ് വൈകിയാണ്. പ്ലാറ്റ്ഫോം 4 ൽ എത്തും."),
    ("malayalam", "ഇത് ബുദ്ധിമുട്ടാണെന്ന് മനസ്സിലാക്കുന്നു. ഇപ്പോൾ ബുക്കിംഗ് നില പരിശോധിക്കുന്നു."),
    ("malayalam", "പുതിയ വിലാസം സംരക്ഷിച്ചു. അടുത്ത ഓർഡർ ഈ വിലാസത്തിലേക്ക് അയക്കും."),
    ("gujarati", "નમસ્તે! તમારો ઓર્ડર આવતીકાલે સાંજ સુધીમાં પહોંચી જશે. ડિલિવરીનું સરનામું બદલવું છે?"),
    ("gujarati", "તમારા ખાતામાં ₹1,250.50 બાકી છે. આગળનો હપ્તો 5:30 PM એ કપાશે."),
    ("gujarati", "Dr. Sharma સાથે મુલાકાત સોમવારે સવારે 10:15 વાગ્યે છે. 10 મિનિટ પહેલાં પહોંચજો."),
    ("gujarati", "તમારી ફરિયાદ નોંધી લીધી છે, ફરિયાદ નંબર 48291. અમારી ટીમ 24 કલાકમાં સંપર્ક કરશે."),
    ("gujarati", "હા, તમારું રિફંડ શરૂ થઈ ગયું છે. 3 થી 5 કામકાજના દિવસમાં ખાતામાં આવી જશે."),
    ("gujarati", "તમારું વીજળી બિલ ₹2,340 છે અને છેલ્લી તારીખ 15 જાન્યુઆરી છે. તમે એપથી ભરી શકો છો."),
    ("gujarati", "કૃપા કરીને તમારો નોંધાયેલ મોબાઈલ નંબર કહો. હું ચકાસણી કોડ મોકલી રહ્યો છું."),
    ("gujarati", "તમારી ટ્રેન 12951 આજે 40 મિનિટ મોડી છે. તે પ્લેટફોર્મ 4 પર આવશે."),
    ("gujarati", "આ હેરાન કરનારું છે તે હું સમજું છું. હું હમણાં તમારી બુકિંગની સ્થિતિ તપાસું છું."),
    ("gujarati", "નવું સરનામું સાચવી લીધું છે. આગળનો ઓર્ડર આ જ સરનામે મોકલાશે."),
    ("punjabi", "ਸਤ ਸ੍ਰੀ ਅਕਾਲ! ਤੁਹਾਡਾ ਆਰਡਰ ਕੱਲ੍ਹ ਸ਼ਾਮ ਤੱਕ ਪਹੁੰਚ ਜਾਵੇਗਾ। ਕੀ ਡਿਲੀਵਰੀ ਦਾ ਪਤਾ ਬਦਲਣਾ ਹੈ?"),
    ("punjabi", "ਤੁਹਾਡੇ ਖਾਤੇ ਵਿੱਚ ₹1,250.50 ਬਾਕੀ ਹਨ। ਅਗਲੀ ਕਿਸ਼ਤ 5:30 PM ਤੇ ਕੱਟੀ ਜਾਵੇਗੀ।"),
    ("punjabi", "Dr. Sharma ਨਾਲ ਮੁਲਾਕਾਤ ਸੋਮਵਾਰ ਸਵੇਰੇ 10:15 ਵਜੇ ਹੈ। 10 ਮਿੰਟ ਪਹਿਲਾਂ ਪਹੁੰਚੋ।"),
    ("punjabi", "ਤੁਹਾਡੀ ਸ਼ਿਕਾਇਤ ਦਰਜ ਕਰ ਲਈ ਹੈ, ਸ਼ਿਕਾਇਤ ਨੰਬਰ 48291। ਸਾਡੀ ਟੀਮ 24 ਘੰਟਿਆਂ ਵਿੱਚ ਸੰਪਰਕ ਕਰੇਗੀ।"),
    ("punjabi", "ਹਾਂ ਜੀ, ਤੁਹਾਡਾ ਰਿਫੰਡ ਸ਼ੁਰੂ ਹੋ ਗਿਆ ਹੈ। 3 ਤੋਂ 5 ਕੰਮਕਾਜੀ ਦਿਨਾਂ ਵਿੱਚ ਖਾਤੇ ਵਿੱਚ ਆ ਜਾਵੇਗਾ।"),
    ("punjabi", "ਤੁਹਾਡਾ ਬਿਜਲੀ ਬਿੱਲ ₹2,340 ਹੈ ਅਤੇ ਆਖਰੀ ਤਾਰੀਖ 15 ਜਨਵਰੀ ਹੈ। ਤੁਸੀਂ ਐਪ ਤੋਂ ਭਰ ਸਕਦੇ ਹੋ।"),
    ("punjabi", "ਕਿਰਪਾ ਕਰਕੇ ਆਪਣਾ ਰਜਿਸਟਰਡ ਮੋਬਾਈਲ ਨੰਬਰ ਦੱਸੋ। ਮੈਂ ਇੱਕ ਪੁਸ਼ਟੀ ਕੋਡ ਭੇਜ ਰਿਹਾ ਹਾਂ।"),
    ("punjabi", "ਤੁਹਾਡੀ ਰੇਲ ਗੱਡੀ 12951 ਅੱਜ 40 ਮਿੰਟ ਲੇਟ ਹੈ। ਇਹ ਪਲੇਟਫਾਰਮ 4 ਤੇ ਆਵੇਗੀ।"),
    ("punjabi", "ਮੈਂ ਸਮਝ ਸਕਦਾ ਹਾਂ ਕਿ ਇਹ ਪਰੇਸ਼ਾਨ ਕਰਨ ਵਾਲਾ ਹੈ। ਮੈਂ ਹੁਣੇ ਤੁਹਾਡੀ ਬੁਕਿੰਗ ਦੀ ਸਥਿਤੀ ਵੇਖਦਾ ਹਾਂ।"),
    ("punjabi", "ਨਵਾਂ ਪਤਾ ਸੰਭਾਲ ਲਿਆ ਗਿਆ ਹੈ। ਅਗਲਾ ਆਰਡਰ ਇਸੇ ਪਤੇ ਤੇ ਭੇਜਿਆ ਜਾਵੇਗਾ।"),
    ("indian_english", "Hello! Your order will arrive by tomorrow evening. Would you like me to change the delivery address?"),
    ("indian_english", "Your account balance is ₹1,250.50, and the next instalment will be deducted at 5:30 PM."),
    ("indian_english", "Your appointment with Dr. Sharma is on Monday at 10:15 AM. Please arrive 10 minutes early."),
    ("indian_english", "I have registered your complaint, and the complaint number is 48291. Our team will call within 24 hours."),
    ("indian_english", "Yes, your refund has been started. It should reach your account in 3 to 5 working days."),
    ("indian_english", "Your electricity bill is ₹2,340 and the due date is 15 January. You can pay it from the app."),
    ("indian_english", "Please tell me your registered mobile number. I am sending a verification code now."),
    ("indian_english", "Your train 12951 is running 40 minutes late today, and it will arrive on platform 4."),
    ("indian_english", "I understand this is frustrating. Let me check your booking status right now."),
    ("indian_english", "Your new address has been saved. The next order will be sent to this address."),
    ("indian_english", "You can see the offer at https://example.in/offers. Please use the coupon code SAVE20."),
    ("indian_english", "Alright, I have cancelled the subscription. Is there anything else I can help with?"),
    ("hindi", "आपका पार्सल आज शाम 6:45 PM तक आ सकता है। डिलीवरी साथी का नंबर संदेश में भेजा गया है।"),
    ("hinglish", "Aapka parcel aaj shaam 6:45 PM tak aa sakta hai. Delivery partner ka number SMS mein bheja gaya hai."),
    ("tamil", "உங்கள் பார்சல் இன்று மாலை 6:45 PM க்குள் வரலாம். டெலிவரி நபரின் எண் செய்தியில் அனுப்பப்பட்டது."),
    ("telugu", "మీ పార్శిల్ ఈరోజు సాయంత్రం 6:45 PM లోపు రావచ్చు. డెలివరీ వ్యక్తి నంబర్ సందేశంలో పంపబడింది."),
    ("bengali", "আপনার পার্সেল আজ সন্ধ্যা 6:45 PM এর মধ্যে আসতে পারে। ডেলিভারি কর্মীর নম্বর বার্তায় পাঠানো হয়েছে।"),
    ("marathi", "तुमचे पार्सल आज संध्याकाळी 6:45 PM पर्यंत येऊ शकते. डिलिव्हरी व्यक्तीचा क्रमांक संदेशात पाठवला आहे."),
    ("kannada", "ನಿಮ್ಮ ಪಾರ್ಸೆಲ್ ಇಂದು ಸಂಜೆ 6:45 PM ಒಳಗೆ ಬರಬಹುದು. ವಿತರಣಾ ವ್ಯಕ್ತಿಯ ಸಂಖ್ಯೆ ಸಂದೇಶದಲ್ಲಿ ಕಳುಹಿಸಲಾಗಿದೆ."),
    ("malayalam", "നിങ്ങളുടെ പാഴ്സൽ ഇന്ന് വൈകുന്നേരം 6:45 PM നകം എത്തിയേക്കാം. ഡെലിവറി വ്യക്തിയുടെ നമ്പർ സന്ദേശത്തിൽ അയച്ചിട്ടുണ്ട്."),
    ("gujarati", "તમારું પાર્સલ આજે સાંજે 6:45 PM સુધીમાં આવી શકે છે. ડિલિવરી વ્યક્તિનો નંબર સંદેશમાં મોકલ્યો છે."),
    ("punjabi", "ਤੁਹਾਡਾ ਪਾਰਸਲ ਅੱਜ ਸ਼ਾਮ 6:45 PM ਤੱਕ ਆ ਸਕਦਾ ਹੈ। ਡਿਲੀਵਰੀ ਵਾਲੇ ਦਾ ਨੰਬਰ ਸੁਨੇਹੇ ਵਿੱਚ ਭੇਜਿਆ ਗਿਆ ਹੈ।"),
    ("indian_english", "Your parcel can arrive by 6:45 PM today. The delivery person's number has been sent by message."),
    ("hindi", "श्रीमती वर्मा, आपका बीमा 31 मार्च को समाप्त होगा। नवीनीकरण के लिए ₹4,999.00 का भुगतान करना होगा।"),
    ("hinglish", "Mrs. Verma, aapka insurance 31 March ko expire hoga. Renewal ke liye ₹4,999.00 pay karna hoga."),
    ("indian_english", "Mrs. Verma, your insurance expires on 31 March. Renewal needs a payment of ₹4,999.00."),
]

# Speculative revisions: a draft prefix is later replaced by a different continuation.
REVISIONS: list[tuple[str, str]] = [
    ("Aapka order kal", "Aapka order aaj shaam tak aa jayega."),
    ("Your refund will", "Your refund has already been credited."),
    ("आपका बिल ₹1,250", "आपका बिल ₹2,340 है और अंतिम तिथि 15 जनवरी है।"),
    ("Dr. Sharma is", "Dr. Mehta is available on Monday at 10:15 AM."),
    ("Main aapki booking", "Main aapki complaint register kar raha hoon."),
    ("The train is", "The train will arrive on platform 4 at 6:45 PM."),
    ("உங்கள் ஆர்டர் நாளை", "உங்கள் ஆர்டர் இன்று மாலை வந்துவிடும்."),
    ("మీ రీఫండ్", "మీ ఫిర్యాదు నమోదు చేశాను."),
]


def tokenize_stream(text: str) -> list[str]:
    """Split into language-model-like pieces, keeping the trailing space on each piece."""
    parts = re.findall(r"\S+\s*", text)
    return parts


def token_interval_ms(index: int) -> float:
    return 25.0 + (index * 7) % 16  # 25..40 ms


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    frac = k - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


PROTECTED_PATTERNS = [
    re.compile(r"₹\s?\d{1,3}(?:,\d{2,3})*(?:\.\d+)?"),
    re.compile(r"\b\d{1,2}:\d{2}\b"),
    re.compile(r"\b(?:Dr|Mr|Mrs|Ms|Prof)\.", re.IGNORECASE),
    re.compile(r"डॉ\."),
    re.compile(r"https?://\S+|www\.\S+"),
    re.compile(r"\b\d+\.\d+\b"),
]


def protected_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    for pat in PROTECTED_PATTERNS:
        for m in pat.finditer(text):
            spans.append((m.start(), m.end()))
    return spans


DANGLING_END = {
    "a", "an", "the", "my", "to", "of", "for", "and", "or", "with", "from",
    "ka", "ke", "ki", "ko", "se", "aur", "का", "के", "की", "को", "से", "और",
    "dr.", "mr.", "mrs.",
}


def boundary_is_bad(full: str, left: str, right: str) -> bool:
    """A split is bad if it falls inside a protected span, or leaves a dangling fragment."""
    if not right.strip():
        return False
    cut = len(left)
    # Map left length onto full text by searching prefix.
    idx = full.find(left.strip())
    if idx < 0:
        cut_pos = len(left)
    else:
        cut_pos = idx + len(left.strip())
    for start, end in protected_spans(full):
        if start < cut_pos < end:
            return True
    left_words = left.strip().split()
    right_words = right.strip().split()
    # A one-word chunk is a dangling fragment only when it is not a finished
    # short sentence or greeting (those end with . ? ! or danda).
    if len(left_words) == 1 and len(full.split()) > 2 and left.strip()[-1:] not in ".?!।":
        return True
    if len(right_words) == 1 and len(left_words) >= 1 and not right.strip()[-1:] in ".?!।":
        # dangling one-word tail is judged when it is the next chunk; count here once
        if len(right_words[0]) <= 3:
            return True
    if left_words and left_words[-1].lower().strip(",;") in DANGLING_END:
        return True
    if left.rstrip().endswith(("Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "डॉ.")):
        return True
    if re.search(r"\d[.,:]$", left.rstrip()) and right.lstrip()[:1].isdigit():
        return True
    if left.rstrip().endswith(":") and re.match(r"\d", right.lstrip()):
        return True
    return False


def make_chunker(name: str) -> Any:
    if name == "sentence":
        return SentenceChunker()
    if name == "fixed6":
        return FixedWordChunker(6)
    if name == "v8":
        return AdaptiveChunker()
    if name == "upgraded":
        return ProsodyChunker()
    raise KeyError(name)


def run_stream(name: str, text: str) -> dict[str, Any]:
    chunker = make_chunker(name)
    pieces = tokenize_stream(text)
    now = 0.0
    emitted: list[tuple[float, str]] = []
    for i, piece in enumerate(pieces):
        now += token_interval_ms(i)
        if name == "v8":
            out = chunker.push(piece, now_ms=now)
        else:
            out = chunker.push(piece)
        for chunk in out:
            emitted.append((now, chunk))
    if name == "v8":
        tail = chunker.flush()
    else:
        tail = chunker.flush()
    for chunk in tail:
        emitted.append((now, chunk))
    chunks = [c for _, c in emitted if c.strip()]
    first_ms = emitted[0][0] if emitted else now
    # If the first emitted chunk is empty, skip
    for t, c in emitted:
        if c.strip():
            first_ms = t
            break
    return {"chunks": chunks, "first_ms": first_ms, "stream_ms": now}


def evaluate_system(name: str) -> dict[str, Any]:
    firsts: list[float] = []
    bad = 0
    boundaries = 0
    subsequent_lengths: list[int] = []
    examples: list[dict[str, Any]] = []
    for language, text in REPLIES:
        result = run_stream(name, text)
        chunks = result["chunks"]
        firsts.append(result["first_ms"])
        for i in range(len(chunks) - 1):
            boundaries += 1
            right = " ".join(chunks[i + 1:])
            if boundary_is_bad(text, chunks[i], chunks[i + 1]):
                bad += 1
        for chunk in chunks[1:]:
            subsequent_lengths.append(len(chunk.split()))
        if len(examples) < 4:
            examples.append({"language": language, "chunks": chunks, "first_ms": result["first_ms"]})
    # speed
    sample = REPLIES[0][1]
    pieces = tokenize_stream(sample)
    reps = 40
    t0 = time.perf_counter()
    count = 0
    for _ in range(reps):
        chunker = make_chunker(name)
        for piece in pieces:
            if name == "v8":
                chunker.push(piece, now_ms=0)
            else:
                chunker.push(piece)
            count += 1
        chunker.flush()
    elapsed = time.perf_counter() - t0
    us_per_token = (elapsed / max(count, 1)) * 1_000_000

    wasted = speculative_waste(name)
    return {
        "replies": len(REPLIES),
        "ttfa_p50_ms": round(percentile(firsts, 0.50), 1),
        "ttfa_p95_ms": round(percentile(firsts, 0.95), 1),
        "ttfa_mean_ms": round(statistics.mean(firsts), 1),
        "bad_split_rate": round(bad / boundaries, 4) if boundaries else 0.0,
        "bad_splits": bad,
        "boundaries": boundaries,
        "avg_subsequent_chunk_words": round(statistics.mean(subsequent_lengths), 2) if subsequent_lengths else 0.0,
        "wasted_chars_stable": wasted["stable"],
        "wasted_chars_on_revision": wasted["revision"],
        "processor_us_per_token": round(us_per_token, 2),
        "examples": examples,
    }


class SpeculativeStabilityGate:
    """Hold synthesized chunks until the draft prefix is confirmed.

    Confirmation means the next streamed token continues the same draft, or the
    stream ends. If the draft is revised before confirmation, held chunks are
    cancelled and never counted as spoken. Baselines have no gate and speak
    each chunk as soon as the chunker emits it.
    """

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.held: list[str] = []
        self.spoken: list[str] = []

    def on_chunks(self, chunks: list[str]) -> None:
        if self.enabled:
            self.held.extend(chunks)
        else:
            self.spoken.extend(chunks)

    def confirm(self) -> None:
        self.spoken.extend(self.held)
        self.held = []

    def cancel(self) -> None:
        self.held = []


def _spoken_on_draft(name: str, draft: str, final: str | None) -> str:
    """Return text that would already have been sent to voice synthesis."""
    gate = SpeculativeStabilityGate(enabled=(name == "upgraded"))
    chunker = make_chunker(name)
    pieces = tokenize_stream(draft + " ")
    for i, piece in enumerate(pieces):
        if name == "v8":
            out = chunker.push(piece, now_ms=float(i))
        else:
            out = chunker.push(piece)
        gate.on_chunks(out)
        # A following token that continues the draft confirms the held prefix.
        if i > 0:
            gate.confirm()
    if final is None:
        gate.on_chunks(chunker.flush())
        gate.confirm()
        return " ".join(gate.spoken)
    # Revision arrives before the draft is finished: cancel anything still held.
    if name == "upgraded":
        gate.cancel()
    else:
        gate.on_chunks(chunker.flush())
    return " ".join(gate.spoken + gate.held)


def speculative_waste(name: str) -> dict[str, float]:
    stable_waste = 0.0
    revision_waste = 0.0
    for draft, final in REVISIONS:
        spoken_stable = _spoken_on_draft(name, final, None)
        # Stable stream: spoken text must be part of the final reply.
        if spoken_stable and spoken_stable.replace(" ", "") not in final.replace(" ", ""):
            stable_waste += len(spoken_stable)
        spoken_draft = _spoken_on_draft(name, draft, final)
        if spoken_draft and not final.startswith(spoken_draft.strip()):
            revision_waste += len(spoken_draft)
    n = max(len(REVISIONS), 1)
    return {"stable": round(stable_waste / n, 2), "revision": round(revision_waste / n, 2)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    systems = {
        "Industry standard A: sentence chunker": "sentence",
        "Industry standard B: fixed 6-word chunker": "fixed6",
        "VaaniStream v8 AdaptiveChunker": "v8",
        "VaaniStream upgraded prosody-aware chunker": "upgraded",
    }
    report = {"replies": len(REPLIES), "systems": {}}
    for label, key in systems.items():
        report["systems"][label] = evaluate_system(key)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
