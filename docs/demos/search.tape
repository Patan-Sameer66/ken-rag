# Demo 1 (spec v2 §10): terminal — index a repo, search by meaning, get cited results, then ask.
# Record: install VHS (https://github.com/charmbracelet/vhs), start `ollama serve`, then
#   DEMO_REPO=/tmp/httpx vhs docs/demos/search.tape        -> docs/demos/search.gif
Output docs/demos/search.gif
Set Shell "bash"
Set FontSize 16
Set Width 1200
Set Height 720
Set TypingSpeed 40ms
Set Theme "Catppuccin Mocha"

Hide
Type "cd ${DEMO_REPO:-.} && clear" Enter
Show

Type "ken add ." Sleep 300ms Enter
Sleep 8s
Type 'ken search "where are retries handled"' Sleep 300ms Enter
Sleep 3s
Type 'ken search "TimeoutException" -n 4' Sleep 300ms Enter
Sleep 3s
Type 'ken ask --one-shot "how does the client decide to retry a request?"' Sleep 300ms Enter
Sleep 15s
