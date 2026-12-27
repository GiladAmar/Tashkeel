import os,pickle,json,numpy as np
os.environ['TF_USE_LEGACY_KERAS']='1'; os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import tf_keras
from tf_keras.preprocessing.sequence import pad_sequences
inv=pickle.load(open('Shakkala/shakkala/dictionary/input_vocab_to_int.pickle','rb'))
MAX=315
s="وقالت مجلة نيوزويك الأمريكية إن الوضع في المنطقة يزداد تعقيدا"
ids=pad_sequences([[inv.get(c,inv['<UNK>']) for c in s]],maxlen=MAX,padding='post')[0].tolist()
model=tf_keras.models.load_model('Shakkala/shakkala/model/second_model6.h5',compile=False)
logits=model.predict(np.array([ids]),verbose=0)[0]
argmax=np.argmax(logits,1).tolist()
json.dump({'ids':ids,'argmax':argmax,'text_len':len(s)},open('ref.json','w'))
print('ref saved; first 20 argmax over real chars:',argmax[:len(s)])
