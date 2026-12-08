from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import base64
import json

app = Flask(__name__)
CORS(app) # Permite que o HTML acesse a API

@app.route('/api/processar', methods=['POST'])
def processar_imagem():
    try:
        dados = request.json
        imagem_base64 = dados['imagem'].split(',')[1]
        modo_processamento = dados.get('modo', 'contorno') # 'contorno' ou 'densidade'
        
        # Decodifica a imagem
        imagem_bytes = base64.b64decode(imagem_base64)
        array_np = np.frombuffer(imagem_bytes, np.uint8)
        imagem_cv = cv2.imdecode(array_np, cv2.IMREAD_COLOR)
        
        # 1. Converte para Tons de Cinza (OpenCV usa BGR por padrão)
        cinza = cv2.cvtColor(imagem_cv, cv2.COLOR_BGR2GRAY)
        
        # 2. Redução de Ruído (Blur) - Essencial para imagens pesadas (como pinturas)
        suavizada = cv2.GaussianBlur(cinza, (5, 5), 0)
        
        # 3. Detecção de Bordas com Canny (Otimizado)
        # Os limites (50, 150) podem ser ajustados conforme a imagem
        bordas = cv2.Canny(suavizada, 50, 150)
        
        if modo_processamento == 'densidade':
            # Aplica uma dilatação para engrossar as bordas se for modo densidade
            kernel = np.ones((3,3), np.uint8)
            bordas = cv2.dilate(bordas, kernel, iterations=1)
            # Aplica um filtro de erosão para tirar ruídos menores
            bordas = cv2.erode(bordas, kernel, iterations=1)
        
        # 4. Inverte a imagem (fundo branco, traço preto)
        resultado_final = cv2.bitwise_not(bordas)
        
        # 5. Codifica de volta para Base64 para enviar ao frontend
        _, buffer = cv2.imencode('.jpg', resultado_final)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'status': 'sucesso',
            'imagem_processada': f'data:image/jpeg;base64,{img_base64}',
            'resolucao': f'{imagem_cv.shape[1]}x{imagem_cv.shape[0]}',
            'pontos_detectados': int(np.count_nonzero(bordas))
        })
        
    except Exception as e:
        return jsonify({'status': 'erro', 'mensagem': str(e)}), 500

@app.route('/api/historico', methods=['GET'])
def obter_historico():
    # Simulação de API de banco de dados. 
    # Em produção, aqui você usaria SQLite/PostgreSQL.
    return jsonify({'historico': ["Nenhum item salvo no servidor ainda."]})

if __name__ == '__main__':
    print("🚀 Servidor Python rodando em http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)