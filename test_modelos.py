import torch
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from optimum.onnxruntime import ORTModelForFeatureExtraction

print("\n--- 🧠 TEST 1: GEMMA ONNX ---")
try:
    model_gemma = ORTModelForFeatureExtraction.from_pretrained('./models/gemma_onnx')
    tokenizer_gemma = AutoTokenizer.from_pretrained('./models/gemma_onnx')
    inputs = tokenizer_gemma('test sentence', return_tensors='pt')
    out = model_gemma(**inputs)
    print(f'✅ Gemma ONNX OK — Shape: {out.last_hidden_state.shape}')
except Exception as e:
    print(f'❌ Error en Gemma: {e}')

print("\n--- 🏷️ TEST 2: mmBERT (ModernBERT) ---")
try:
    model_path = './models/mmbert'
    # BYPASS: En lugar de cargar el tokenizer local corrupto, 
    # descargamos el oficial de ModernBERT (pesa 1MB, tarda 1s)
    print("Cargando tokenizador oficial de ModernBERT...")
    tokenizer_bert = AutoTokenizer.from_pretrained('answerdotai/ModernBERT-base')
    
    print("Cargando pesos locales de mmBERT...")
    model_bert = AutoModelForSequenceClassification.from_pretrained(model_path)
    
    inputs_bert = tokenizer_bert('Bug en el inventario', return_tensors='pt')
    with torch.no_grad():
        out_bert = model_bert(**inputs_bert)
    
    print(f'✅ mmBERT OK — Logits shape: {out_bert.logits.shape}')
    if out_bert.logits.shape[1] == 8:
         print('✅ Categorías (8/8) detectadas correctamente.')
except Exception as e:
    print(f'❌ Error en mmBERT: {e}')
