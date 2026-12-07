
import gradio as gr
import requests
import os
import csv
from pathlib import Path
from pypdf import PdfReader
from docx import Document
from openpyxl import load_workbook

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODELO = "qwen2.5:3b"
LIMITE_TEXTO = 18000


def extrair_arquivo(caminho):
    extensao = Path(caminho).suffix.lower()
    nome = os.path.basename(caminho)

    if extensao == ".txt":
        try:
            with open(caminho, "r", encoding="utf-8-sig") as f:
                texto = f.read()
        except UnicodeDecodeError:
            with open(caminho, "r", encoding="cp1252") as f:
                texto = f.read()

    elif extensao == ".pdf":
        pdf = PdfReader(caminho)
        texto = "\n".join(
            pagina.extract_text() or ""
            for pagina in pdf.pages
        )

    elif extensao == ".docx":
        doc = Document(caminho)
        partes = [p.text for p in doc.paragraphs]

        for tabela in doc.tables:
            for linha in tabela.rows:
                partes.append(
                    " | ".join(celula.text for celula in linha.cells)
                )

        texto = "\n".join(partes)

    elif extensao == ".csv":
        with open(caminho, "r", encoding="utf-8-sig",
                  newline="") as f:
            texto = "\n".join(
                " | ".join(linha)
                for linha in csv.reader(f)
            )

    elif extensao == ".xlsx":
        planilha = load_workbook(
            caminho, read_only=True, data_only=True
        )
        partes = []

        for aba in planilha.worksheets:
            partes.append(f"\nPLANILHA: {aba.title}")

            for linha in aba.iter_rows(values_only=True):
                partes.append(
                    " | ".join(
                        str(valor) if valor is not None else ""
                        for valor in linha
                    )
                )

        planilha.close()
        texto = "\n".join(partes)

    else:
        raise ValueError(f"Formato não suportado: {extensao}")

    return f"\n\nARQUIVO: {nome}\n{texto}"


def carregar_arquivos(arquivos):
    if not arquivos:
        return "", "Selecione pelo menos um arquivo.", ""

    conteudo = ""
    nomes = []

    try:
        for arquivo in arquivos:
            caminho = arquivo if isinstance(arquivo, str) else arquivo.name

            conteudo += extrair_arquivo(caminho)
            nomes.append(os.path.basename(caminho))

        if not conteudo.strip():
            return "", "Não foi possível extrair texto dos arquivos.", ""

        tamanho_original = len(conteudo)
        conteudo = conteudo[:LIMITE_TEXTO]

        status = "Documentos carregados:\n" + "\n".join(nomes)

        if tamanho_original > LIMITE_TEXTO:
            status += (
                "\nAtenção: o texto foi limitado a "
                f"{LIMITE_TEXTO} caracteres nesta versão."
            )

        return conteudo, status, conteudo[:2500]

    except Exception as erro:
        return "", f"Erro ao ler documento: {erro}", ""


def responder(mensagem, historico, documentos):
    historico = historico or []

    if not mensagem.strip():
        return historico, ""

    if not documentos:
        historico = historico + [
            {
                "role": "assistant",
                "content": "Primeiro, carregue um documento para análise."
            }
        ]
        return historico, ""

    mensagens = [
        {
            "role": "system",
            "content": (
                "Você é um assistente especializado em analisar documentos. "
                "Responda em português, com clareza e precisão. "
                "Não invente informações. "
                "Se não encontrar uma informação, diga isso claramente.\n\n"
                "CONTEÚDO DOS DOCUMENTOS:\n" + documentos
            )
        }
    ]

    for item in historico[-6:]:
        if isinstance(item, dict) and item.get("role") in ["user", "assistant"]:
            mensagens.append({
                "role": item["role"],
                "content": item["content"]
            })

    mensagens.append({
        "role": "user",
        "content": mensagem
    })

    try:
        resposta = requests.post(
            OLLAMA_URL,
            json={
                "model": MODELO,
                "messages": mensagens,
                "stream": False,
                "options": {
                    "temperature": 0.2,
                    "num_ctx": 4096
                }
            },
            timeout=300
        )

        resposta.raise_for_status()
        resultado = resposta.json()["message"]["content"]

    except requests.exceptions.ConnectionError:
        resultado = (
            "Não consegui conectar ao Ollama. "
            "Verifique se o Ollama está aberto."
        )

    except requests.exceptions.Timeout:
        resultado = (
            "O modelo demorou demais para responder. "
            "Tente uma pergunta mais curta."
        )

    except Exception as erro:
        resultado = f"Erro ao consultar a IA: {erro}"

    novo_historico = historico + [
        {"role": "user", "content": mensagem},
        {"role": "assistant", "content": resultado}
    ]

    return novo_historico, ""


with gr.Blocks(title="Minha IA Local") as app:

    gr.Markdown(
        """
        # Minha Inteligência Artificial Local

        ### Assistente pessoal conectado ao Qwen 2.5 3B

        Envie documentos e faça perguntas sobre o conteúdo.
        Os arquivos são processados localmente.
        """
    )

    documentos = gr.State("")

    gr.Markdown("## 1. Envie seus documentos")

    arquivos = gr.File(
        label="Selecionar arquivos",
        file_count="multiple",
        file_types=[".pdf", ".txt", ".docx", ".csv", ".xlsx"],
        type="filepath"
    )

    carregar = gr.Button(
        "Carregar documentos",
        variant="primary"
    )

    status = gr.Textbox(
        label="Status",
        interactive=False,
        lines=3
    )

    previa = gr.Textbox(
        label="Prévia do conteúdo extraído",
        interactive=False,
        lines=6
    )

    carregar.click(
        fn=carregar_arquivos,
        inputs=arquivos,
        outputs=[documentos, status, previa]
    )

    gr.Markdown("## 2. Converse com seus documentos")

    chat = gr.Chatbot(
        label="Conversa com a IA",
        height=400
    )

    pergunta = gr.Textbox(
        label="Sua pergunta",
        placeholder="Exemplo: Faça um resumo do documento."
    )

    enviar = gr.Button(
        "Enviar pergunta",
        variant="primary"
    )

    enviar.click(
        fn=responder,
        inputs=[pergunta, chat, documentos],
        outputs=[chat, pergunta]
    )

    pergunta.submit(
        fn=responder,
        inputs=[pergunta, chat, documentos],
        outputs=[chat, pergunta]
    )


if __name__ == "__main__":
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True
    )
