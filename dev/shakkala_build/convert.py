import os, sys, types
os.environ['TF_USE_LEGACY_KERAS']='1'
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
# stub out tensorflow_decision_forests (not needed for keras layers conversion)
stub = types.ModuleType('tensorflow_decision_forests')
sys.modules['tensorflow_decision_forests'] = stub
import tf_keras
model=tf_keras.models.load_model('Shakkala/shakkala/model/second_model6.h5', compile=False)
import tensorflowjs as tfjs
print("tfjs version", tfjs.__version__)
tfjs.converters.save_keras_model(model, 'tfjs_model')
print("DONE")
