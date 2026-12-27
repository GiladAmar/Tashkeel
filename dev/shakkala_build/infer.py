import os
os.environ['TF_USE_LEGACY_KERAS']='1'
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import pickle, numpy as np
import tf_keras
from tf_keras.preprocessing.sequence import pad_sequences

MAX=315
d='Shakkala/shakkala/dictionary'
inv=pickle.load(open(os.path.join(d,'input_vocab_to_int.pickle'),'rb'))
outv=pickle.load(open(os.path.join(d,'output_int_to_vocab.pickle'),'rb'))

model=tf_keras.models.load_model('Shakkala/shakkala/model/second_model6.h5', compile=False)
model.summary()
print("INPUT SHAPE", model.input_shape, "OUTPUT SHAPE", model.output_shape)

harakat=[1614,1615,1616,1618,1617,1611,1612,1613]
connector=1617

def combine_text_with_harakat(input_sent, output_sent):
    input_length=len(input_sent); output_length=len(output_sent)
    for i in range(0,(input_length-output_length)): output_sent.append("")
    text=""
    for character,haraka in zip(input_sent,output_sent):
        if haraka=='<UNK>' or haraka=='ـ': haraka=''
        text+=character+""+haraka
    return text

def diacritize(text):
    ids=[[inv.get(ch, inv['<UNK>']) for ch in text]]
    ids=pad_sequences(ids, maxlen=MAX, padding='post')
    logits=model.predict(ids, verbose=0)[0]
    print("RAW OUTPUT SHAPE", logits.shape)
    out=[]
    for pred in np.argmax(logits,1):
        v=outv[pred]
        if v=='<PAD>': continue
        out.append(v)
    return combine_text_with_harakat(text, out), logits.shape

for s in ["وقالت مجلة نيوزويك الأمريكية إن الوضع في المنطقة يزداد تعقيدا",
          "فإن لم يكونا كذلك أتى بما يقتضيه الحال وهذا أولى"]:
    res,shp=diacritize(s)
    print("IN :",s)
    print("OUT:",res)
    print()

# write sanity
s="وقالت مجلة نيوزويك الأمريكية إن الوضع في المنطقة يزداد تعقيدا"
res,shp=diacritize(s)
with open('sanity.txt','w',encoding='utf8') as f:
    f.write("INPUT: "+s+"\n")
    f.write("RAW OUTPUT SHAPE: "+str(shp)+"\n")
    f.write("RECONSTRUCTED: "+res+"\n")
print("wrote sanity.txt")
