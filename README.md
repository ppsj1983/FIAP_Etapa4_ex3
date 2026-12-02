# FIAP - Faculdade de Informática e Administração Paulista

<p align="center">
<img width="600" height="150" alt="Image" src="https://github.com/user-attachments/assets/5746c27f-0276-4eb3-b7da-6f249578a58d" /></a>
</p>

<br>

# 🎓 Graduação ON em Inteligência Artificial  
## 📚  Visão Computacional na Clínica

## 👨‍🎓 Integrantes: 
- <a href="https://www.linkedin.com/in/paulo-pereira-de-souza-junior-mba-msc-0b497825/">Paulo Pereira de Souza Junior</a>

## 👨‍🎓 Apresentacao: 
- <a href="https://youtu.be/xR4rtQ4Wquw">Video Apresentação - YOUTUBE</a>

## 👨‍🎓 Diretório Colab: 
- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/paulo/cardio-ia/blob/main/cardioia_treino.ipynb)

## 👩🏻‍💻 CardioIA para a análise de dados médicos com da Visão Computacional, desenvolver um protótipo capaz de transformar imagens médicas simuladas em informações interpretáveis, auxiliando a tomada de decisão clínica. Utilização de redes neurais convolucionais (CNNs), pré-processamento e classificação de imagens, aplicadas em um contexto realista de apoio à saúde.

## 👩🏻‍💻 Linha de Pesquisa: Fase 4 - Superando Limites: Era da Mobilidade e Visão Inteligente
 
# CardioIA — Treino, Calibração e Diagnóstico Top-2 (5 Hipóteses Iniciais → 2 Prováveis)

---

## 📋 Visão Geral do Pipeline

O código executa um fluxo completo dividido em 5 etapas principais:
1. **Preparação e Cruzamento de Dados:** Lê o arquivo `Data_Entry_2017.csv`, cruza com as imagens `.png` disponíveis na pasta local, filtra patologias com suporte mínimo e constrói vetores binários multirrótulo para 15 classes.
<div align="center">
  <h4>1. Identificação dos Arquivos de Imagem (<code>.png</code>)</h4>
  <img width="715" alt="id_imagens" src="https://github.com/user-attachments/assets/b0c2bf36-0e08-4b74-939d-f12d7a5fe3af" />
  <br/><br/>
  <h4>2. Resultado do Merge com o DataFrame (<code>2.459 linhas x 11 colunas</code>)</h4>
  <img width="100%" alt="merge_data_frame_imagens" src="https://github.com/user-attachments/assets/48496e35-3d07-48f0-b75c-86fe260e3408" />
</div>

2. **Prevenção de Vazamento de Dados (*Data Leakage*):** Utiliza `GroupShuffleSplit` agrupado por `paciente_numero` (80% treino / 20% validação), garantindo que exames do mesmo paciente não apareçam simultaneamente no treino e na validação.
3. **Arquitetura Multimodal (CNN + Metadados):** Extrai características visuais via *backbone* pré-treinado (`resnet34`, `densenet121` ou `resnet18`) e concatena com metadados normalizados (`idade` e `proporção`) antes da camada classificadora.
4. **Treinamento em Duas Fases e Calibração:** Treina a rede em duas etapas (aquecimento da *head* + *fine-tuning* fino) e otimiza limiares de decisão individuais por patologia com base no F1-Score.
5. **Inferência em Funil (5 Hipóteses → 2 Prováveis):** Avalia a base completa a partir do checkpoint salvo (`.pth`), ranqueando 5 hipóteses iniciais e filtrando as 2 mais prováveis para o diagnóstico final.
6. **Exemplos de Radiografias Analisadas (Dataset):**
<p align="center">
  <img src="https://github.com/user-attachments/assets/7acb6042-384b-4a55-b767-cd2011a4c03f" alt="00000003_000" width="19%" />
  <img src="https://github.com/user-attachments/assets/39dfdc06-2cd9-4947-afca-236a0513995d" alt="00000013_000" width="19%" />
  <img src="https://github.com/user-attachments/assets/4b3df9a1-ac71-47fe-b253-1ec1596caae2" alt="00000116_000" width="19%" />
  <img src="https://github.com/user-attachments/assets/c343e07b-97a6-43e8-9427-6c7a62ffc8f0" alt="00000150_000" width="19%" />
  <img src="https://github.com/user-attachments/assets/fd58456c-47c6-490e-a4ef-4c79634eb798" alt="00000193_000" width="19%" />
</p>

---

## 🔄 Arquitetura e Fluxo de Decisão

```mermaid
flowchart TD
    %% Entradas
    subgraph IN ["1. Entrada Multimodal"]
        IMG["🖼️ Radiografia PNG<br/>(PadToSquare + Resize 224x224)"]
        META["📋 Metadados Clínicos<br/>(Idade / 100 + Proporção H/W)"]
    end

    %% Extração e Fusão
    subgraph NET ["2. Rede Neural Multimodal (CardioMultiLabelCNN)"]
        BACKBONE["🧠 Backbone Pré-treinado (ResNet34)<br/>• Fase 1 (Épocas 1-3): Congelado<br/>• Fase 2 (Épocas 4-20): Fine-tuning (layer3/4)"]
        CONCAT(("Concatenação<br/>[feat_dim + 2]"))
        HEAD["🎯 Camada Classificadora (Head)<br/>Linear(256) → ReLU → Dropout(0.35) → Linear(15)"]
    end

    %% Calibração
    subgraph CAL ["3. Probabilidades e Calibração"]
        SIG["📊 Função Sigmoide<br/>15 Probabilidades Independentes"]
        THR["⚖️ Score Calibrado<br/>Razão = Probabilidade / Limiar da Classe"]
    end

    %% Funil Top-5 -> Top-2
    subgraph FUNNEL ["4. Funil de Diagnóstico"]
        TOP5["🔍 Camada Inicial: Top-5 Hipóteses<br/>(Triagem ranqueada pelo Score Calibrado)<br/>📄 detalhe_5_hipoteses_iniciais.csv"]
        TOP2["✅ Camada Final: Top-2 Prováveis<br/>(Filtro das 2 hipóteses mais fortes)<br/>📄 diagnostico_2_hipoteses_provaveis.csv"]
        DEC["🩺 Diagnóstico Principal (Top-1)<br/>Modo: top1_calibrado"]
    end

    %% Conexões
    IMG --> BACKBONE
    BACKBONE --> CONCAT
    META --> CONCAT
    CONCAT --> HEAD
    HEAD --> SIG
    SIG --> THR
    THR --> TOP5
    TOP5 -->|"Retém as 2 maiores razões"| TOP2
    TOP2 --> DEC

    %% Estilização
    style IN fill:#f0f4f8,stroke:#90cdf4,stroke-width:2px
    style NET fill:#ebf8ff,stroke:#4299e1,stroke-width:2px
    style CAL fill:#faf5ff,stroke:#9f7aea,stroke-width:2px
    style FUNNEL fill:#f0fff4,stroke:#48bb78,stroke-width:2px
```

---

## ⚙️ Configurações Centralizadas

Os parâmetros de controle ficam centralizados na primeira célula do notebook:

| Parâmetro | Valor Padrão | Descrição |
| :--- | :--- | :--- |
| `ARQUITETURA_BACKBONE` | `"resnet34"` | Modelo base de visão (`resnet34`, `densenet121` ou `resnet18`). |
| `LIMITE_MAXIMO_IMAGENS` | `2459` | Limite total de imagens cruzadas entre o CSV e o diretório. |
| `MIN_SUPORTE_PATOLOGIA` | `15` | Quantidade mínima de ocorrências para uma patologia ser treinada individualmente. |
| `USAR_POS_WEIGHT` | `True` (Teto `1.6`) | Aplica pesos na função de perda (`BCEWithLogitsLoss`) para compensar desbalanceamento de classes. |
| `EPOCAS` / `EPOCAS_AQUECIMENTO_HEAD` | `20` / `3` | Total de épocas e épocas dedicadas apenas ao treinamento da camada final (*head*). |
| `LR_HEAD` / `LR_FINETUNE` | `1.5e-3` / `3.5e-5` | Taxas de aprendizado (*Learning Rates*) para a Fase 1 e Fase 2, respectivamente. |
| `BATCH_SIZE_TREINO` / `EVAL` | `64` / `128` | Tamanho dos lotes para treino e avaliação. |
| `CACHE_IMAGENS_RAM` | `True` | Armazena imagens pré-processadas (224x224) em memória RAM para acelerar as épocas (até 5.000 imagens). |
| `CALIBRAR_LIMIARES_POR_CLASSE` | `True` | Calcula limiares ótimos individuais por patologia na validação e aplica fatores de ajuste (`AJUSTES_LIMIAR_CLASSE`). |
| `TOP_K_HIPOTESES_INICIAIS` | `5` | Quantidade de hipóteses levantadas na triagem inicial. |
| `TOP_K_HIPOTESES_PROVAVEIS` | `2` | Quantidade de hipóteses finais retidas como diagnóstico provável. |

---

## 🧠 As Duas Camadas (Fases) de Aprendizado

Para evitar a destruição dos pesos pré-treinados (*catastrophic forgetting*) logo no início do treino, o modelo utiliza uma estratégia de aprendizado progressivo em **duas fases** com agendador `CosineAnnealingLR`:

### 1. Fase 1: Aquecimento da Camada Classificadora (*Head* — Épocas 1 a 3)
* **O que acontece:** Todos os pesos do *backbone* convolucional (`ResNet34`) permanecem congelados (`requires_grad = False`).
* **Objetivo:** Treinar exclusivamente a rede densa final (`Linear(feat_dim + 2 -> 256) -> ReLU -> Dropout(0.35) -> Linear(256 -> 15)`) com uma taxa de aprendizado mais alta (`LR_HEAD = 1.5e-3`). Isso permite que os pesos recém-inicializados se adaptem à fusão das features visuais com os metadados clínicos sem desestabilizar os filtros visuais pré-treinados.

### 2. Fase 2: Ajuste Fino Profundo (*Fine-Tuning* — Épocas 4 a 20)
* **O que acontece:** Os blocos convolucionais mais profundos do *backbone* são descongelados (`layer3` e `layer4` na ResNet; ou `denseblock4` e `norm5` na DenseNet).
* **Objetivo:** Refinar os extratores de características visuais de alto nível especificamente para padrões radiográficos (opacidades, derrames, cardiomegalia, etc.), utilizando uma taxa de aprendizado reduzida (`LR_FINETUNE = 3.5e-5`) para ajustes suaves. Ao final de cada época, o modelo é avaliado por um **score combinado** (`35% Top-1 + 30% F1-Weighted + 35% F1-Macro`), restaurando automaticamente os pesos da melhor época (Época 12 nesta execução).

<div align="center">
  <img width="958" alt="Evolução do Treinamento em 20 Épocas" src="https://github.com/user-attachments/assets/3907cc61-dc61-4010-ba31-d8e8c913102d" />
  <br/>
</div>

---

## 🎯 Funil de Diagnóstico: 5 Hipóteses Iniciais → 2 Prováveis

Na etapa de inferência, o sistema não ordena as doenças apenas pela probabilidade bruta, mas sim pela **razão de calibração** ($\text{Score Calibrado} = \frac{\text{Probabilidade}}{\text{Limiar da Classe}}$). Isso evita que classes muito frequentes (como *No Finding* ou *Infiltration*) dominem sempre o topo do ranking.

### Camada Inicial: Triagem de 5 Hipóteses (`TOP_K_HIPOTESES_INICIAIS = 5`)
* O modelo calcula a probabilidade sigmoide para todas as 15 patologias e divide cada valor pelo limiar calibrado específico daquela classe.
* As **5 patologias com maior razão acima do limiar** são selecionadas e registradas no relatório detalhado (`detalhe_5_hipoteses_iniciais.csv`), classificadas por faixa de confiança (*Alta*, *Moderada* ou *Baixa*).
<div align="center">
  <img width="824" height="395" alt="5_hipoteses" src="https://github.com/user-attachments/assets/bba5e724-5d3f-4427-9731-11bec2c806fb" />
  <br/>
</div>

### Camada Final: Refinamento para 2 Hipóteses Prováveis (`TOP_K_HIPOTESES_PROVAVEIS = 2`)
* A partir das 5 hipóteses iniciais, o funil retém apenas as **2 primeiras posições (Top-2)** como hipóteses diagnósticas prováveis.
* **Decisão Principal:** De acordo com `MODO_DECISAO_PRINCIPAL = "top1_calibrado"`, a 1ª hipótese ranqueada assume o diagnóstico principal (ou, caso configurado como `"melhor_acima_limiar"`, seleciona entre as duas aquela com maior probabilidade absoluta que tenha superado seu limiar).
* **Resultados Obtidos (Base de 2.459 imagens):**
  * **Acurácia Top-1 Exata:** `46.81%` (1.151/2.459)
  * **Acurácia Top-1 Multirrótulo:** `53.40%` (1.313/2.459)
  * **Acurácia Top-2 (2 Prováveis):** `72.14%` (1.774/2.459)
<div align="center">
  <img width="837" height="315" alt="2_hipoteses" src="https://github.com/user-attachments/assets/d7812710-a0ed-4571-91f1-a091954619f2" />
  <br/>
</div>
---

## 🌐 Aplicação Web e API REST (Flask)

O arquivo `app.py` (servidor Flask) disponibiliza tanto uma **interface web interativa** para upload de radiografias quanto uma **API REST** para integração externa, utilizando o modelo treinado (`cardioia_cnn_flask.pth`) em memória.

### ⚙️ Principais Recursos
* **Processamento em Memória:** Lê as imagens enviadas (`BytesIO`, limite de até **50 MB** por lote) e aplica `PadToSquare` + redimensionamento (`224x224`) sem salvar arquivos temporários em disco.
* **Metadados Automáticos:** Calcula automaticamente a proporção $\frac{\text{Altura}}{\text{Largura}}$ da imagem enviada e utiliza `50 anos` como padrão caso a idade do paciente não seja informada.
* **Calibração e Funil Top-5 → Top-2:** Aplica os limiares individuais salvos no checkpoint para classificar a confiança (*Alta*, *Moderada* ou *Baixa*) e retornar as **5 hipóteses iniciais** e as **2 mais prováveis**.
* **Aceleração de Hardware:** Detecta automaticamente `CUDA` (com suporte a `AMP`) ou executa via `CPU`.
<div align="center">
  <img width="1155" height="726" alt="tela_sistema" src="https://github.com/user-attachments/assets/acf69e18-5235-453f-a8cd-10488c78ae33" />
  <br/>
</div>
---
