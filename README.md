# Meeting Assistant 2.0 — MOVER MVP local

A interface web local grava ou recebe áudio, transcreve com Whisper M02/W04,
atribui falantes com Nemotron L04b Vulkan Q8_0 e produz uma minuta revisável.
O perfil provisório padrão é **Qwen3.5-9B Q4_K_M**, com llama.cpp b12464 Vulkan,
modelo inteiro na placa quando ele cabe, raciocínio desativado, 8.192 tokens de contexto e temperatura
0,1. A representação é sequence-v1. O fluxo E11-D extrai achados com evidências
e gera uma visão geral em uma segunda chamada.

## Executar no Windows

Coloque este repositório e o checkout MOVER (`MeetingAssistant`) lado a lado, em qualquer disco, e rode `run_web.bat`. Se o MOVER estiver em outro lugar, informe a pasta de uma destas formas (a primeira encontrada vale):

1. variável de ambiente `MOVER_ROOT`;
2. chave `"mover_root"` no `config.json` (caminho absoluto ou relativo a esta pasta, por exemplo `"../MeetingAssistant"`);
3. padrão: a pasta irmã `..\MeetingAssistant`.

`run_web.bat` usa o Python de `%MOVER_ROOT%\.venv-diarization`; defina `MOVER_PYTHON` para apontar outro interpretador. Equivalente manual no PowerShell, a partir desta pasta, com a verificação de artefatos do release:

~~~powershell
$env:MOVER_ROOT = (Resolve-Path ..\MeetingAssistant).Path
# Use the local, already verified receipt and installed microphone packages.
$env:MOVER_MINUTES_PREFLIGHT = '<path-to-local-preflight-receipt>'
$env:MOVER_MEETING_DIR = Join-Path $env:LOCALAPPDATA 'MOVER\meetings'
$env:MOVER_MINUTES_PROFILE = 'qwen35-9b'
$py = Join-Path $env:MOVER_ROOT '.venv-diarization\Scripts\python.exe'

& $py -B -m mover_release_minutes --preflight
if ($LASTEXITCODE) { throw 'A verificação de artefatos falhou.' }
& $py -B .\web.py
~~~

Abra [127.0.0.1:8765](http://127.0.0.1:8765/) se o navegador não abrir automaticamente. `config.json` controla a porta, diretório de saída, idioma da ata e parâmetros de captura. O launcher não instala pacotes. A verificação lê hashes dos
artefatos locais e não carrega modelos.
Para escolher um modelo menor, defina **qwen35-4b** explicitamente antes de
iniciar. Para restaurar o fluxo antigo, escolha **legacy-qwen3-4b**. A seleção
do modelo não muda automaticamente após falha de recurso ou verificação. Consulte o
[relatório de entrega](docs/MOVER_MVP_INTEGRATION.md) para as limitações do perfil menor.

### Placa de vídeo e modo leve

É preciso ter uma placa NVIDIA com o driver instalado: a transcrição usa CUDA.
Antes de cada ata ou tradução, o app consulta o `nvidia-smi`, vê a memória livre
e escolhe quanto do Qwen3.5-9B fica na placa. O resto fica na memória RAM.

| Memória livre na placa | Camadas na placa | Tempo da ata no PC de teste |
|---|---|---|
| 6.055 MiB ou mais | todas (33) | 1x |
| 4.564 MiB ou mais | 22 | cerca de 2x |
| 3.075 MiB ou mais | 11 | cerca de 3x |
| menos que isso | a ata não começa e o app explica o motivo | |

Os limites somam a memória medida em 30/12/2026 e uma folga de 768 MiB. O texto
da ata pode mudar um pouco entre as três divisões. Para ensaiar uma placa menor,
defina `MOVER_GPU_FREE_MIB` (por exemplo, `5000`) antes de iniciar o app.

- O microfone grava WAV antes de solicitar a GPU. A transcrição começa ao parar.
  Áudios retidos podem ser baixados ou recuperados na área de recuperação.
- **Capturar chamada** grava junto o microfone e o som que sai do computador
  (Meet, WeCom ou outro aplicativo), pelo loopback do próprio Windows, sem
  instalar nada. Escolha a saída em que você ouve a chamada e use fone: em
  caixas de som, a voz dos outros também entra pelo microfone. O microfone é
  gravado mesmo com você no mudo na chamada, e qualquer outro som da mesma
  saída também entra. Avise os participantes antes de gravar.
- Os achados, suas citações e a visão geral ficam separados. Reuniões longas
  usam extração sequencial limitada, ainda sem validação. O aplicativo marca
  saídas parciais quando o processamento ou a síntese ficam incompletos.
- Identifique falantes e corrija ações, prazos e responsáveis na versão da ata.
  O áudio e as evidências originais permanecem associados aos IDs estáveis.
- A ata começa como minuta. Revise os fatos e referências, confirme os campos
  de ações e use **Publicar como final**. Novas edições exigem nova revisão.
  Atas parciais permanecem como minutas.
- Os dados de reuniões ficam na pasta privada configurada. A validação de
  permissões é um aviso para revisão pelo operador ou pela equipe de TI.
  Use somente gravações autorizadas.

O [checklist de 30 minutos](docs/MOVER_MVP_INTEGRATION.md#validação-do-operador)
cobre captura física, processamento local, revisão e exportação.

## Revisão, idioma e exportação

Automático utiliza W04. Português, English e 简体中文 ativam o perfil de
decodificação explícita M02 para áudio monolíngue; fala mista pode perder
qualidade. As lacunas de texto e de tempo são indicadas separadamente.

A ata original aparece primeiro. Os outros dois idiomas são preparados em segundo plano usando os achados da versão salva. A troca de idioma usa o cache e não executa inferência. Use Preparar idiomas para atas antigas. Correções salvas invalidam o cache e agendam a atualização.
Revise a fidelidade semântica e os nomes antes de distribuir. PDF utiliza o navegador Chromium local (configurável por MOVER_PDF_BROWSER); DOCX não requer Word. O menu Exportar possui um apêndice opcional de evidências.
Markdown e JSON continuam disponíveis. Nenhum exportador solicita inferência.

A extração sequencial é limitada a 16 janelas; a duração suportada depende
da densidade de tokens. Não há capacidade fixa garantida em minutos.

A interface organiza a revisão em visão geral, transcrição, participantes e plano de ação. Correções manuais do resumo, achados e ações preservam os resultados originais.
