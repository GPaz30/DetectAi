<h1 align="center">🎥 DetectAI — Detector de Movimento</h1>

<p align="center">
  Detecta, separa e identifica objetos em movimento em vídeos de câmera fixa.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-111F68" alt="YOLOv8">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
</p>

---

## 📌 Sobre o projeto

Trabalho prático da disciplina **Algoritmos de Processamento de Imagem**, com o professor **Hériclys Borges**.

O **DetectAI** analisa vídeos de câmera fixa (rua, portão, estacionamento). Ele encontra o que está **em movimento**, remove as **sombras**, desenha uma **caixa** em volta de cada objeto e diz se é **pessoa, veículo ou animal**. Cada etapa do processamento aparece na tela, para mostrar o que cada filtro faz com a imagem.

## ⚙️ Como funciona

Numa câmera fixa, o **fundo quase não muda**. O programa aprende como é o fundo e marca como movimento tudo o que for diferente dele.

```
Vídeo → Pré-processamento → Subtração de fundo (MOG2) → Remoção de sombras
      → Limpeza morfológica → Contornos e caixas → Nome do objeto → Resultado
```

| Etapa | O que acontece |
|---|---|
| **Pré-processamento** | O quadro é reduzido para 640 px, convertido para tons de cinza e suavizado com desfoque gaussiano. |
| **Subtração de fundo** | O MOG2 (OpenCV) compara cada pixel com o fundo aprendido: branco é movimento. |
| **Remoção de sombras** | Código do grupo, em HSV: um pixel mais escuro que o fundo, mas da mesma cor, é sombra. |
| **Limpeza** | A mediana, a abertura e o fechamento tiram ruídos e tapam buracos. |
| **Caixas** | Cada mancha vira uma caixa; as muito pequenas são descartadas e objetos grudados são separados (watershed). |
| **Nome** | Cada caixa recebe o nome *Pessoa*, *Veículo* ou *Animal*, e uma votação entre quadros evita que ele fique trocando. |

O nome dos objetos pode vir de dois modos:

- 🤖 **Inteligente (YOLO):** um modelo de IA pronto (YOLOv8), treinado com o conjunto COCO.
- 🧠 **Treinado pelo grupo:** um modelo próprio (árvore de decisão, floresta aleatória, gradient boosting ou k-NN) que recebe medidas da caixa e a silhueta do objeto (HOG). O YOLO rotulou os exemplos de treino automaticamente, e os casos que ele não soube resolver ficaram a cargo do grupo. No teste, acertou **94%**.

## 🚀 Instalação

**Pré-requisitos:** [Python 3.10+](https://www.python.org/downloads/) (marque *"Add Python to PATH"*) e [VS Code](https://code.visualstudio.com/) com a extensão **Python**.

**1. Baixe o projeto**
```bash
git clone https://github.com/GPaz30/DetectAi.git
cd DetectAi
```

**2. Crie e ative o ambiente virtual**
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
> No VS Code também dá para criar pelo atalho `Ctrl+Shift+P` → **Python: Create Environment** → **Venv**.

**3. Instale as bibliotecas**
```bash
pip install -r requirements.txt
```

**4. Rode**
```bash
streamlit run app.py
```

O programa abre no navegador, em `http://localhost:8501`. O YOLO (`yolov8s.pt`) é **baixado sozinho** no primeiro uso, e por isso a primeira vez precisa de internet.

> 💡 Para abrir numa janela própria, sem navegador: `pip install pywebview` e depois dois cliques em `DetectAI.vbs`.

## 🖥️ Como usar

1. Envie um vídeo pela barra lateral (`.mp4`, `.avi`, `.mov`, `.mkv`).
2. Escolha o reconhecimento: **Inteligente (YOLO)** ou **Treinado pelo grupo**.
3. Clique em **Processar vídeo** e acompanhe as etapas e a contagem de objetos.
4. Para treinar o modelo do grupo, use a aba **Treinamento** e clique em **Treinar com o YOLO**.

## ⚠️ Problemas conhecidos

- **Objetos juntos viram uma caixa só:** pessoas lado a lado ou um carro atrás de outro formam uma única mancha de movimento. Um grupo de pessoas pode, por exemplo, ser chamado de *Veículo*.
- **Troca de classificação:** o nome pode mudar quando objetos se juntam ou se separam, ou quando um veículo entra pela borda da imagem.
- **Objetos distantes não são detectados:** têm poucos pixels e são apagados pela limpeza ou descartados pelo tamanho mínimo.
- **Animais:** havia poucos exemplos de treino, e o modelo do grupo quase sempre os confunde com veículos.
- **Só funciona com câmera fixa:** se a câmera se move, a imagem inteira "se mexe". Objetos parados por muito tempo viram fundo.

## 📁 Estrutura

```
DetectAi/
├── app.py               # interface (Streamlit)
├── config.py            # parâmetros ajustáveis
├── deteccao.py          # pré-processamento, MOG2, sombras, morfologia e contornos
├── reconhecimento.py    # nome dos objetos (YOLO ou modelo do grupo)
├── rastreamento.py      # acompanha os objetos e estabiliza as caixas
├── caracteristicas.py   # medidas e HOG de cada objeto
├── exemplos.py          # coleta e rotulação dos exemplos
├── treinar_modelo.py    # treino e avaliação do modelo do grupo
├── processamento.py     # junta todas as etapas
├── desenho.py           # desenha caixas e nomes
├── dataset/             # exemplos de treino
├── modelo/              # modelo treinado e relatório
└── requirements.txt     # bibliotecas
```

## 👥 Integrantes

| Nome | Matrícula |
|---|---|
| Gabriel Leandro Paz E Silva | 202402344358 |
| Felipe Silva Carvalho | 202302399711 |
| André Filipe Da Silva Andrade | 202403476843 |
| Guilherme Teixeira Carvalho Dantas | 202303449658 |
