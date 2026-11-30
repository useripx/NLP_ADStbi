import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# inisialisasi sastrawi sekali saja biar cepat
stemmer = StemmerFactory().create_stemmer()
stopword_factory = StopWordRemoverFactory()
stopwords = set(stopword_factory.get_stop_words())

# tambahan kata singkatan medsos yang sering muncul
stopwords.update(['yg', 'dgn', 'utk', 'dg', 'nya', 'gak', 'ga', 'nggak', 'enggak', 'aja', 'nih', 'sih', 'kok', 'deh', 'ya', 'klo', 'kl', 'udh', 'sdh', 'blm', 'jd', 'jgn', 'krn', 'tp', 'tapi', 'atau', 'dan', 'di', 'ke', 'dari'])

def case_folding(teks):
    return str(teks).lower()

def cleaning(teks):
    # hapus url, mention, hashtag, angka, tanda baca
    teks = re.sub(r'http\S+|www\S+|https\S+', '', teks)
    teks = re.sub(r'@\w+|#\w+', '', teks)
    teks = re.sub(r'\d+', '', teks)
    teks = re.sub(r'[^\w\s]', ' ', teks)
    teks = re.sub(r'\s+', ' ', teks).strip()
    return teks

def tokenisasi(teks):
    return teks.split()

def hapus_stopword(tokens):
    return [kata for kata in tokens if kata not in stopwords and len(kata) > 1]

def stemming(tokens):
    return [stemmer.stem(kata) for kata in tokens]

def preprocess(teks, pakai_stemming=True):
    teks = case_folding(teks)
    teks = cleaning(teks)
    tokens = tokenisasi(teks)
    tokens = hapus_stopword(tokens)
    if pakai_stemming:
        tokens = stemming(tokens)
    return ' '.join(tokens)

if __name__ == '__main__':
    contoh = "Gak banyak gembor-gembor tapi mematikan juga peralatan perang merek Wuling dari China! https://t.co/abc"
    print("Asli   :", contoh)
    print("Hasil  :", preprocess(contoh))
