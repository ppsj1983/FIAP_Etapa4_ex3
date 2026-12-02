from io import BytesIO
import os
from pathlib import Path
import time

from flask import Flask, jsonify, render_template_string, request
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
import torchvision.transforms.functional as TF

# ==============================================================================
# 1. CONFIGURAÇÃO DA APLICAÇÃO FLASK E DO CHECKPOINT (.PTH)
# ==============================================================================
PASTA_PROJETO = Path(os.environ.get("CARDIOIA_PROJETO", r"C:\Users\Paulo\Documents\FIAP\cardioia\EX_04_sem_2"))
CAMINHO_PTH = Path(os.environ.get("CARDIOIA_PTH", str(PASTA_PROJETO / "cardioia_cnn_flask.pth")))

TOP_K_INICIAIS = 5
TOP_K_PROVAVEIS = 2
MODO_DECISAO_PRINCIPAL = "top1_calibrado"  # "top1_calibrado" ou "melhor_acima_limiar"
EXIGIR_LIMIAR_PARA_PREDICAO = False
USAR_AMP_CUDA = True

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB por requisição

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
amp_enabled = bool(USAR_AMP_CUDA and device.type == "cuda")
if device.type == "cpu":
    torch.set_num_threads(max(1, torch.get_num_threads()))


# ==============================================================================
# 2. PRÉ-PROCESSAMENTO E ARQUITETURA CNN (COMPATÍVEL COM O TREINO)
# ==============================================================================
class PadToSquare:
    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        m = max(w, h)
        return TF.pad(
            img,
            ((m - w) // 2, (m - h) // 2, (m - w + 1) // 2, (m - h + 1) // 2),
            fill=0,
        )


class CardioMultiLabelCNN(nn.Module):
    def __init__(self, num_classes: int, backbone_name: str = "resnet34"):
        super().__init__()
        b_name = str(backbone_name).lower()
        if b_name == "densenet121":
            backbone = models.densenet121(weights=None)
            feat_dim = backbone.classifier.in_features
            backbone.classifier = nn.Identity()
        elif b_name == "resnet34":
            backbone = models.resnet34(weights=None)
            feat_dim = backbone.fc.in_features
            backbone.fc = nn.Identity()
        else:
            backbone = models.resnet18(weights=None)
            feat_dim = backbone.fc.in_features
            backbone.fc = nn.Identity()

        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(feat_dim + 2, 256),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(256, num_classes),
        )

    def forward(self, x, meta):
        return self.head(torch.cat([self.backbone(x), meta], dim=1))


def carregar_artefato_checkpoint(caminho_pth: Path) -> dict:
    if not caminho_pth.exists():
        raise FileNotFoundError(f"Arquivo de checkpoint não encontrado: {caminho_pth}")

    ckpt = torch.load(caminho_pth, map_location=device)
    classes = list(ckpt["classes"])
    num_classes = int(ckpt.get("num_classes", len(classes)))
    backbone_name = str(ckpt.get("backbone_name", "resnet34"))
    img_size = int(ckpt.get("img_size", 224))
    norm_mean = list(ckpt.get("normalize_mean", [0.485, 0.456, 0.406]))
    norm_std = list(ckpt.get("normalize_std", [0.229, 0.224, 0.225]))
    limiar_padrao = float(ckpt.get("limiar_padrao", 0.5))
    limiares_por_classe = {
        c: float(ckpt.get("limiares_por_classe", {}).get(c, limiar_padrao))
        for c in classes
    }
    limiares_vec = np.array([limiares_por_classe[c] for c in classes], dtype=np.float32)

    modelo = CardioMultiLabelCNN(num_classes=num_classes, backbone_name=backbone_name).to(device)
    modelo.load_state_dict(ckpt["model_state_dict"])
    modelo.eval()

    transform_eval = transforms.Compose([
        PadToSquare(),
        transforms.Resize((img_size, img_size), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])

    return {
        "modelo": modelo,
        "classes": classes,
        "backbone_name": backbone_name,
        "img_size": img_size,
        "limiar_padrao": limiar_padrao,
        "limiares_por_classe": limiares_por_classe,
        "limiares_vec": limiares_vec,
        "transform_eval": transform_eval,
        "melhor_epoca": ckpt.get("melhor_epoca"),
        "aviso_governanca": ckpt.get(
            "aviso_governanca",
            "Protótipo educacional/de apoio; não substitui avaliação médica.",
        ),
    }


ARTEFATO = carregar_artefato_checkpoint(CAMINHO_PTH)


# ==============================================================================
# 3. INFERÊNCIA E RANQUEAMENTO (5 INICIAIS -> 2 PROVÁVEIS)
# ==============================================================================
def ranquear_hipoteses(probs_img: np.ndarray) -> list[dict]:
    classes = ARTEFATO["classes"]
    limiares_vec = ARTEFATO["limiares_vec"]
    k_efetivo = max(1, min(TOP_K_INICIAIS, len(classes)))

    razao_limiar = probs_img / np.maximum(limiares_vec, 1e-4)
    indices_ordenados = np.argsort(razao_limiar)[::-1][:k_efetivo]

    hipoteses = []
    for rank_pos, idx_c in enumerate(indices_ordenados, start=1):
        prob_c = float(probs_img[idx_c])
        thr_c = float(limiares_vec[idx_c])
        razao_c = float(razao_limiar[idx_c])
        acima_thr = bool(prob_c >= thr_c)

        if prob_c >= max(0.75, thr_c * 1.35):
            faixa = "Alta"
        elif acima_thr:
            faixa = "Moderada"
        else:
            faixa = "Baixa"

        hipoteses.append({
            "rank": rank_pos,
            "patologia": classes[idx_c],
            "probabilidade": round(prob_c, 4),
            "probabilidade_pct": round(prob_c * 100.0, 2),
            "limiar_classe": round(thr_c, 4),
            "razao_limiar": round(razao_c, 4),
            "acima_limiar": acima_thr,
            "nivel_precisao": f"{prob_c * 100:.2f}% ({faixa})",
        })
    return hipoteses


def diagnosticar_imagem_bytes(
    image_bytes: bytes,
    nome_arquivo: str,
    idade_anos: float | None = None,
    proporcao_img: float | None = None,
) -> dict:
    t0 = time.perf_counter()

    with Image.open(BytesIO(image_bytes)) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        prop_calc = float(proporcao_img) if proporcao_img is not None else (float(h) / float(w) if w > 0 else 1.0)
        img_tensor = ARTEFATO["transform_eval"](rgb).unsqueeze(0).to(device)

    idade_norm = (
        float(idade_anos) / 100.0
        if idade_anos is not None and not np.isnan(idade_anos)
        else 0.5
    )
    meta_tensor = torch.tensor([[idade_norm, float(prop_calc)]], dtype=torch.float32).to(device)

    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = ARTEFATO["modelo"](img_tensor, meta_tensor)
            probs = torch.sigmoid(logits.float()).squeeze(0).cpu().numpy()

    hipoteses_5 = ranquear_hipoteses(probs)
    k_prov = max(1, min(TOP_K_PROVAVEIS, len(hipoteses_5)))
    hipoteses_2 = hipoteses_5[:k_prov]

    h1 = hipoteses_2[0]
    candidatas_acima = [h for h in hipoteses_2 if h["acima_limiar"]]

    if MODO_DECISAO_PRINCIPAL == "melhor_acima_limiar" and candidatas_acima:
        escolhida = max(candidatas_acima, key=lambda item: item["probabilidade"])
    else:
        escolhida = h1

    pred_principal = escolhida["patologia"]
    prob_principal = escolhida["probabilidade"]
    acima_principal = escolhida["acima_limiar"]

    if EXIGIR_LIMIAR_PARA_PREDICAO and not acima_principal:
        pred_principal = "Nenhuma (abaixo do limiar)"

    todas_probs = {
        ARTEFATO["classes"][i]: round(float(probs[i]), 4)
        for i in range(len(ARTEFATO["classes"]))
    }

    return {
        "arquivo": nome_arquivo,
        "tempo_inferencia_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "metadados_utilizados": {
            "idade_anos": idade_anos,
            "idade_normalizada": round(idade_norm, 4),
            "proporcao_imagem": round(float(prop_calc), 4),
            "dimensoes_originais": f"{w}x{h}",
        },
        "diagnostico_principal": {
            "patologia": pred_principal,
            "probabilidade": prob_principal,
            "probabilidade_pct": round(prob_principal * 100.0, 2),
            "acima_limiar": acima_principal,
            "nivel_precisao": escolhida["nivel_precisao"],
        },
        "hipoteses_provaveis_top2": hipoteses_2,
        "hipoteses_iniciais_top5": hipoteses_5,
        "probabilidades_todas_classes": todas_probs,
        "aviso_governanca": ARTEFATO["aviso_governanca"],
    }


def _parse_float_opcional(valor: str | None) -> float | None:
    if valor is None:
        return None
    texto = str(valor).strip().replace(",", ".")
    if not texto:
        return None
    return float(texto)


# ==============================================================================
# 4. INTERFACE WEB (IMPORTAÇÃO DE QUALQUER IMAGEM DO COMPUTADOR) E ROTAS FLASK
# ==============================================================================
HTML_TEMPLATE = """<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>CardioIA — Diagnóstico por Raio-X (Flask)</title>
  <style>
    body { font-family: Arial, sans-serif; background: #f4f6f9; color: #1f2937; margin: 0; padding: 24px; }
    .container { max-width: 980px; margin: 0 auto; background: #fff; border-radius: 10px; padding: 24px; box-shadow: 0 2px 10px rgba(0,0,0,0.06); }
    h1 { margin-top: 0; font-size: 22px; color: #0f172a; }
    .meta-bar { font-size: 13px; color: #475569; background: #f8fafc; padding: 10px 14px; border-radius: 6px; border: 1px solid #e2e8f0; margin-bottom: 18px; }
    .seletor-box { border: 2px dashed #93c5fd; background: #eff6ff; border-radius: 8px; padding: 16px; margin-bottom: 16px; }
    .seletor-acoes { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 8px; }
    .btn-secundario { background: #0f172a; color: #fff; border: none; padding: 8px 14px; border-radius: 6px; font-size: 13px; font-weight: bold; cursor: pointer; }
    .btn-secundario:hover { background: #1e293b; }
    .arquivos-lista { margin-top: 10px; font-size: 13px; color: #1e3a8a; }
    .form-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin-bottom: 16px; }
    label { display: block; font-size: 13px; font-weight: bold; margin-bottom: 6px; }
    input[type="file"], input[type="number"], input[type="text"] { width: 100%; padding: 8px; border: 1px solid #cbd5e1; border-radius: 6px; box-sizing: border-box; background: #fff; }
    button.btn-primario { background: #2563eb; color: #fff; border: none; padding: 11px 18px; border-radius: 6px; font-weight: bold; cursor: pointer; }
    button.btn-primario:hover { background: #1d4ed8; }
    .card { border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; margin-top: 16px; background: #fcfcfd; }
    .badge { display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 12px; font-weight: bold; background: #dbeafe; color: #1e40af; }
    table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 14px; }
    th, td { border-bottom: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; }
    th { background: #f1f5f9; }
    .aviso { margin-top: 18px; font-size: 12px; color: #64748b; }
    .erro { color: #b91c1c; background: #fef2f2; border: 1px solid #fecaca; padding: 10px 12px; border-radius: 6px; margin-top: 14px; }
  </style>
</head>
<body>
  <div class="container">
    <h1>CardioIA — Diagnóstico por Raio-X (Top-2 Prováveis)</h1>
    <div class="meta-bar">
      <strong>Dispositivo:</strong> {{ device }} |
      <strong>Backbone:</strong> {{ backbone }} |
      <strong>Classes:</strong> {{ num_classes }} |
      <strong>Checkpoint:</strong> {{ checkpoint_nome }}
    </div>

    <form id="diagForm" enctype="multipart/form-data">
      <div class="seletor-box">
        <label for="arquivos">Importar imagem do computador (qualquer pasta ou formato de imagem)</label>
        <input id="arquivos" name="arquivos" type="file" accept="image/*" multiple required />
        <div class="seletor-acoes">
          <button type="button" class="btn-secundario" id="btnEscolherComputador">Escolher Imagem no Computador</button>
          <span style="font-size:12px; color:#334155;">Abre o seletor de arquivos do sistema para importar de qualquer diretório (Área de Trabalho, Downloads, Pastas etc.).</span>
        </div>
        <div id="infoArquivos" class="arquivos-lista">Nenhum arquivo selecionado.</div>
      </div>

      <div class="form-grid">
        <div>
          <label for="idade_anos">Idade do Paciente (anos, opcional)</label>
          <input id="idade_anos" name="idade_anos" type="number" step="0.1" min="0" max="120" placeholder="Ex: 54" />
        </div>
        <div>
          <label for="proporcao_img">Proporção Altura/Largura (opcional)</label>
          <input id="proporcao_img" name="proporcao_img" type="text" placeholder="Automática pela imagem" />
        </div>
      </div>
      <button type="submit" class="btn-primario" id="btnEnviar">Executar Diagnóstico</button>
    </form>

    <div id="mensagemErro" class="erro" style="display:none;"></div>
    <div id="resultados"></div>

    <div class="aviso">{{ aviso_governanca }}</div>
  </div>

  <script>
    const form = document.getElementById("diagForm");
    const inputArquivos = document.getElementById("arquivos");
    const btnEscolher = document.getElementById("btnEscolherComputador");
    const infoArquivos = document.getElementById("infoArquivos");
    const resultadosDiv = document.getElementById("resultados");
    const erroDiv = document.getElementById("mensagemErro");
    const btnEnviar = document.getElementById("btnEnviar");

    btnEscolher.addEventListener("click", () => {
      inputArquivos.click();
    });

    inputArquivos.addEventListener("change", () => {
      const files = Array.from(inputArquivos.files || []);
      if (!files.length) {
        infoArquivos.textContent = "Nenhum arquivo selecionado.";
        return;
      }
      const nomes = files.map(f => f.name).join(", ");
      infoArquivos.textContent = `Selecionado(s) (${files.length}): ${nomes}`;
    });

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      erroDiv.style.display = "none";
      resultadosDiv.innerHTML = "";
      btnEnviar.disabled = true;
      btnEnviar.textContent = "Processando...";

      try {
        const formData = new FormData(form);
        const resp = await fetch("/api/diagnosticar", { method: "POST", body: formData });
        const data = await resp.json();
        if (!resp.ok || data.erro) {
          throw new Error(data.erro || "Falha ao processar o diagnóstico.");
        }

        data.resultados.forEach((item) => {
          const top2Rows = item.hipoteses_provaveis_top2.map(h => `
            <tr>
              <td>${h.rank}º</td>
              <td><strong>${h.patologia}</strong></td>
              <td>${h.probabilidade_pct.toFixed(2)}%</td>
              <td>${(h.limiar_classe * 100).toFixed(2)}%</td>
              <td>${h.nivel_precisao}</td>
              <td>${h.acima_limiar ? "Sim" : "Não"}</td>
            </tr>
          `).join("");

          const top5Str = item.hipoteses_iniciais_top5
            .map(h => `${h.rank}º ${h.patologia} (${h.probabilidade_pct.toFixed(1)}%)`)
            .join(" | ");

          const card = document.createElement("div");
          card.className = "card";
          card.innerHTML = `
            <div>
              <span class="badge">${item.arquivo}</span>
              <span style="font-size:12px; color:#64748b; margin-left:8px;">Inferência: ${item.tempo_inferencia_ms} ms | Dimensões: ${item.metadados_utilizados.dimensoes_originais}</span>
            </div>
            <p style="margin:10px 0 6px;">
              <strong>Diagnóstico principal:</strong> ${item.diagnostico_principal.patologia}
              (${item.diagnostico_principal.nivel_precisao})
            </p>
            <table>
              <thead>
                <tr>
                  <th>Rank</th>
                  <th>Hipótese Provável</th>
                  <th>Probabilidade</th>
                  <th>Limiar</th>
                  <th>Precisão</th>
                  <th>Acima Limiar</th>
                </tr>
              </thead>
              <tbody>${top2Rows}</tbody>
            </table>
            <p style="font-size:12px; color:#475569; margin-top:10px;">
              <strong>Top-5 hipóteses iniciais:</strong> ${top5Str}
            </p>
          `;
          resultadosDiv.appendChild(card);
        });
      } catch (err) {
        erroDiv.textContent = err.message;
        erroDiv.style.display = "block";
      } finally {
        btnEnviar.disabled = false;
        btnEnviar.textContent = "Executar Diagnóstico";
      }
    });
  </script>
</body>
</html>
"""


@app.get("/")
def index():
    return render_template_string(
        HTML_TEMPLATE,
        device=str(device),
        backbone=ARTEFATO["backbone_name"],
        num_classes=len(ARTEFATO["classes"]),
        checkpoint_nome=CAMINHO_PTH.name,
        aviso_governanca=ARTEFATO["aviso_governanca"],
    )


@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "device": str(device),
        "checkpoint": str(CAMINHO_PTH),
        "backbone": ARTEFATO["backbone_name"],
        "classes": ARTEFATO["classes"],
        "top_k_iniciais": TOP_K_INICIAIS,
        "top_k_provaveis": TOP_K_PROVAVEIS,
    })


@app.post("/api/diagnosticar")
def api_diagnosticar():
    arquivos = request.files.getlist("arquivos")
    if not arquivos:
        arquivo_unico = request.files.get("arquivo") or request.files.get("imagem")
        if arquivo_unico:
            arquivos = [arquivo_unico]

    arquivos_validos = [f for f in arquivos if f and f.filename]
    if not arquivos_validos:
        return jsonify({"erro": "Envie pelo menos um arquivo de imagem no campo 'arquivos'."}), 400

    try:
        idade_anos = _parse_float_opcional(
            request.form.get("idade_anos") or request.form.get("idade")
        )
        proporcao_img = _parse_float_opcional(
            request.form.get("proporcao_img") or request.form.get("proporcao")
        )
    except ValueError:
        return jsonify({"erro": "Parâmetros 'idade_anos' ou 'proporcao_img' inválidos."}), 400

    resultados = []
    for arq in arquivos_validos:
        conteudo = arq.read()
        if not conteudo:
            continue
        try:
            res = diagnosticar_imagem_bytes(
                image_bytes=conteudo,
                nome_arquivo=arq.filename,
                idade_anos=idade_anos,
                proporcao_img=proporcao_img,
            )
            resultados.append(res)
        except Exception as exc:
            return jsonify({"erro": f"Erro ao processar '{arq.filename}': {exc}"}), 400

    if not resultados:
        return jsonify({"erro": "Nenhum arquivo válido foi enviado."}), 400

    return jsonify({
        "quantidade_imagens": len(resultados),
        "resultados": resultados,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
