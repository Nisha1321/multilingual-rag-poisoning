"""Rule-based Devanagari -> Latin transliteration (lowercase, no diacritics, schwa deletion). Used for the
strict romanized form and the romanized attack passages; mean char similarity 0.978 to the 120 human-written
strict forms (the LLM reached 0.92 and sometimes translated words instead of romanizing them)."""
import re, unicodedata
V={'अ':'a','आ':'aa','इ':'i','ई':'i','उ':'u','ऊ':'u','ऋ':'ri','ए':'e','ऐ':'ai','ओ':'o','औ':'au','ऑ':'o','ऍ':'e'}
M={'ा':'a','ि':'i','ी':'i','ु':'u','ू':'u','ृ':'ri','े':'e','ै':'ai','ो':'o','ौ':'au','ॉ':'o','ॅ':'e'}
C={'क':'k','ख':'kh','ग':'g','घ':'gh','ङ':'n','च':'ch','छ':'chh','ज':'j','झ':'jh','ञ':'n','ट':'t','ठ':'th','ड':'d','ढ':'dh','ण':'n',
 'त':'t','थ':'th','द':'d','ध':'dh','न':'n','प':'p','फ':'f','ब':'b','भ':'bh','म':'m','य':'y','र':'r','ल':'l','व':'v','श':'sh','ष':'sh',
 'स':'s','ह':'h','क़':'q','ख़':'kh','ग़':'g','ज़':'z','फ़':'f','ड़':'d','ढ़':'rh','ळ':'l'}
NUK={'क':'क़','ख':'ख़','ग':'ग़','ज':'ज़','फ':'फ़','ड':'ड़','ढ':'ढ़'}
DIG=str.maketrans('०१२३४५६७८९','0123456789')
def word(w):
    w=unicodedata.normalize('NFC',w).replace('ज्ञ','ग्य')
    # tokens: list of [kind, text] kind in C,V,X ; consonant carries vowel field
    syl=[]; i=0
    while i<len(w):
        ch=w[i]
        if i+1<len(w) and w[i+1]=='़' and ch in NUK: ch=NUK[ch]; i+=1
        if ch in C: syl.append({'c':C[ch],'v':'a','inh':True})
        elif ch in V: syl.append({'c':'','v':V[ch],'inh':False})
        elif ch in M and syl: syl[-1]['v']=M[ch]; syl[-1]['inh']=False
        elif ch=='्' and syl: syl[-1]['v']=''; syl[-1]['inh']=False; syl[-1]['hal']=True
        elif ch in 'ंँ' and syl: syl[-1]['nas']=True
        elif ch=='ः' and syl: syl[-1]['vis']=True
        else: syl.append({'c':ch,'v':'','inh':False,'raw':True})
        i+=1
    # schwa deletion: final, then medial V C a C V (right to left)
    cons=[k for k,s in enumerate(syl) if not s.get('raw')]
    if syl and syl[-1].get('inh') and len(cons)>1 and not syl[-1].get('vis'): 
        syl[-1]['v']=''; syl[-1]['inh']=False
    for k in range(len(syl)-2,0,-1):
        s=syl[k]
        if not s.get('inh') or s.get('nas'): continue
        prev,nxt=syl[k-1],syl[k+1]
        if prev.get('raw') or nxt.get('raw') or not nxt['c']: continue
        if prev['v']=='' : continue          # preceded by a cluster
        if nxt['v']=='' or s.get('vis'): continue
        s['v']=''; s['inh']=False
    out=''
    for k,s in enumerate(syl):
        v=s['v']
        if s['c']=='' and k>0 and syl[k-1]['v'] and v in ('e','i') : v='y'+v if v=='e' else v
        c=s['c']
        if c=='v' and k>0 and syl[k-1].get('hal'): c='w'
        out+=c+v+('h' if s.get('vis') else '')
        if s.get('nas'):
            n=syl[k+1]['c'][:1] if k+1<len(syl) else ''
            out+='m' if n in ('p','b') else 'n'
    # word-final long vowels: 'aa'->'a', 'ee'->'i' only at end? keep human style
    return out
SPECIAL={'में':'mein','मैं':'main','हैं':'hain','वाले':'wale','वाला':'wala','वाली':'wali','वालों':'walon','लिए':'liye','किए':'kiye','दिए':'diye','गए':'gaye','गई':'gayi','हुए':'hue','हुई':'hui','नहीं':'nahi','यह':'yah','वह':'vah'}
def translit(s):
    s=s.translate(DIG).replace('।','.')
    return re.sub(r'[\u0900-\u097F]+',lambda m:SPECIAL.get(m.group(),word(m.group())),s)
