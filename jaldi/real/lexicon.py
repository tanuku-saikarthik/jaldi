"""Small closed lexicons for the lexical (CPU) judge. Generic English / Hindi / romanized Hindi.

These are cues, not ground truth: the paper's labels come from the LLM judge. The lexical judge is
a cheap cross-check and the CPU smoke path.
"""

from __future__ import annotations

NEGATION = {
    "no", "not", "don't", "dont", "never", "nahi", "nahin", "nahee", "mat",
    "नहीं", "नही", "मत",
}
CORRECTION = {
    "actually", "sorry", "wait", "rather", "instead", "correction", "meant",
    "matlab", "मतलब", "balki", "बल्कि", "dobara", "दोबारा", "oops",
}
QUALIFIER = {
    "but", "only", "unless", "except", "lekin", "लेकिन", "magar", "मगर",
    "sirf", "सिर्फ", "agar", "अगर", "tabhi", "तभी", "bina", "बिना", "without", "if",
}
# words after which a partial is clearly not a finished request
CONTINUATION = {
    "and", "or", "but", "to", "for", "at", "with", "the", "a", "an", "of", "in", "on", "my", "i",
    "aur", "और", "ke", "के", "ki", "की", "ka", "का", "ko", "को", "mein", "में", "se", "से",
    "liye", "लिए", "wala", "वाला", "wali", "वाली", "ya", "या", "कि", "jo", "जो",
    "um", "uh", "so", "matlab", "मतलब", "toh", "तो", "ye", "यह", "woh", "वो", "mujhe", "मुझे",
}
FILLER = {"um", "uh", "hmm", "okay", "ok", "achha", "अच्छा", "haan", "हाँ", "ji", "जी", "toh", "तो",
          "please", "plz", "na", "ना", "yaar", "यार", "thanks", "thank", "you", "dhanyavad", "धन्यवाद"}

MARKERS = NEGATION | CORRECTION | QUALIFIER

# English loanwords commonly written in Devanagari in Hindi transcripts (for code-mix tagging only).
DEVANAGARI_ENGLISH = {
    "ऑर्डर", "आर्डर", "बुकिंग", "बुक", "कैंसल", "कैन्सल", "टिकट", "ऑनलाइन", "ऑफलाइन", "फोन", "मोबाइल",
    "ऐप", "एप", "ऐप्प", "पेमेंट", "रिफंड", "डिलीवरी", "डिलिवरी", "कस्टमर", "केयर", "नंबर", "अकाउंट",
    "बैलेंस", "रिचार्ज", "बिल", "कार्ड", "ओटीपी", "पासवर्ड", "लोकेशन", "रेस्टोरेंट", "रेस्तरां", "टेबल",
    "डॉक्टर", "अपॉइंटमेंट", "क्लिनिक", "हॉस्पिटल", "टैक्सी", "कैब", "ड्राइवर", "ट्रेन", "फ्लाइट",
    "टाइम", "प्लीज", "थैंक्यू", "सॉरी", "ओके", "हेलो", "हैलो", "प्रॉब्लम", "इश्यू", "सर्विस", "ऑफर",
    "डिस्काउंट", "कूपन", "सब्सक्रिप्शन", "प्लान", "रिपोर्ट", "मैसेज", "कॉल", "लिंक", "वेबसाइट", "इंटरनेट",
}
