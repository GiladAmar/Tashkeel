import pickle, json, os
d = 'Shakkala/shakkala/dictionary'
with open(os.path.join(d,'input_vocab_to_int.pickle'),'rb') as f:
    inv = pickle.load(f)
with open(os.path.join(d,'output_int_to_vocab.pickle'),'rb') as f:
    outv = pickle.load(f)
print("=== INPUT vocab->int ===", type(inv), "len", len(inv))
for k,v in inv.items():
    print(repr(k), [hex(ord(c)) for c in k] if isinstance(k,str) else k, "->", v)
print("=== OUTPUT int->vocab ===", type(outv), "len", len(outv))
for k,v in sorted(outv.items()):
    print(k, "->", repr(v), [hex(ord(c)) for c in v] if isinstance(v,str) else v)
# dump json
inv_json = {k:v for k,v in inv.items()}
json.dump(inv_json, open('input_vocab.json','w',encoding='utf8'), ensure_ascii=False, indent=1)
out_json = {str(k):v for k,v in outv.items()}
json.dump(out_json, open('output_classes.json','w',encoding='utf8'), ensure_ascii=False, indent=1)
print("dumped json")
