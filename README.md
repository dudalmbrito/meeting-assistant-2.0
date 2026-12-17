# Meeting Assistant — MOVER MVP local

A interface FastAPI de Leonardo continua em `web.py`. Neste ramo experimental, o fluxo normal usa M02 CUDA, Nemotron Vulkan e Qwen3 via llama.cpp Vulkan, com os modelos já adquiridos no checkout MOVER. O fluxo funciona localmente sem Ollama ou serviços externos.

## Executar no Windows

Coloque este repositório e o checkout MOVER (`MeetingAssistant`) lado a lado, em qualquer disco, e rode `run_web.bat`. Se o MOVER estiver em outro lugar, informe a pasta de uma destas formas (a primeira encontrada vale):

1. variável de ambiente `MOVER_ROOT`;
2. chave `"mover_root"` no `config.json` (caminho absoluto ou relativo a esta pasta, por exemplo `"../MeetingAssistant"`);
3. padrão: a pasta irmã `..\MeetingAssistant`.

`run_web.bat` usa o Python de `%MOVER_ROOT%\.venv-diarization`; defina `MOVER_PYTHON` para apontar outro interpretador. Equivalente manual no PowerShell, a partir desta pasta:

```powershell
$env:MOVER_ROOT = (Resolve-Path ..\MeetingAssistant).Path
& "$env:MOVER_ROOT\.venv-diarization\Scripts\python.exe" -B .\web.py
```

Abra [127.0.0.1:8765](http://127.0.0.1:8765/) se o navegador não abrir automaticamente. `config.json` controla a porta, diretório de saída, idioma da ata e parâmetros de captura. A seleção dos modelos e o perfil final não vêm do arquivo legado. O launcher não instala pacotes.

- **Abrir áudio** gera transcrição, atribuição anônima e ata. O histórico e os arquivos de texto, Markdown e JSON permanecem disponíveis.
- **Microfone** depende de `sounddevice` no ambiente escolhido, além de um dispositivo de entrada. A transcrição ao vivo é provisória. Ao parar, o áudio gravado passa pelo processamento final. O microfone aguarda validação em um ambiente com essa dependência.
- **Importar texto ou regerar ata** funciona com entradas anteriores. Quando disponível, a transcrição estruturada conserva a atribuição e os IDs. Um TXT legado entra como texto sem atribuição acústica verificável.

As pastas ignoradas de saída guardam áudio PCM, transcrição original e normalizada, RTTM e correções, telemetria e atas. Use apenas gravações autorizadas. Os IDs de evidência na ata apontam para as unidades originais. Sobreposições, transições e cobertura incompleta podem deixar os falantes sem atribuição. Nomes, prazos e decisões precisam de revisão humana.

O alvo de desenvolvimento é a RTX A2000 12 GB. A avaliação anterior de 4 GB para a arquitetura original não se aplica a este MVP. O empacotamento antigo de desktop aguarda validação neste ramo. Veja o [relatório da integração](docs/MOVER_MVP_INTEGRATION.md).
