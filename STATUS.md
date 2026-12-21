# STATUS — btc-cycle-lab

Porty: 8511 (dashboard Streamlit, `run.py dashboard`), 8512 (podgląd `docs/`, konfiguracja `btc-site` w `GM/.claude/launch.json`)
Etap: działa sam w chmurze — badanie zakończone (wynik negatywny), robot handluje na papierze, strona odświeża się codziennie

## Jak to chodzi
- GitHub Actions `lab.yml` co 15 min: tik robota → `docs/agent_feed.json`; raz dziennie po 08:00 (Warszawa): dane, roszczenia, przebudowa `docs/`, push.
- Stan (baza, dziennik, rejestr) żyje zaszyfrowany (`STATE_KEY`) w cache Actions i na gałęzi `lab-state`. Lokalne `data/` jest stare — nie przebudowywać `docs/` lokalnie do pusha.
- Strona: Vercel, projekt `mycripto` → https://mycripto.vercel.app/ (każdy push na `main` = deploy; `lab-state` wyłączona w `vercel.json`). Osadzona w ramce na https://quasipi.tech/btc (ukryta: `noindex`, poza menu; źródło w `GM/quasipi-sites`).
- Ścieżka Cloudflare (`functions/`, `scripts/cloud_deploy.sh`) leży nieużywana — brak sekretów, krok w `lab.yml` nic nie robi.

## Następny krok
Sprawdzić po przebudowie 2026-12-22 (po 08:00), że na trader.html widać sekcję „A second rule, on trial" z datą startu 2026-12-21 i rosnącą liczbą dni. Potem zaglądać do próby raz na miesiąc — ocena dopiero po ok. 180 dniach (ok. 2027-06-19). Wyłączyć GitHub Pages (Settings → Pages → Source: None) — zbędna kopia strony.

## Ostatnia sesja
2026-12-21 - XRP/XLM/HBAR dolozone jako monety bez halvingu (`run.py coins`): regula 50/200 przegrywa na nich tak samo jak na BTC (-78/-73/-56%), wiec wynik negatywny sie przenosi. Potem uczciwe poszukiwanie reguly (`run.py search`): wybor na starszych 65% historii, ocena raz na zapieczetowanej reszcie. Zwyciezca - cena powyzej sredniej z 50 dni - pobil trzymanie o +75% przy p=0,025. NIE jest to jeszcze wynik: okno testowe zawiera krach -64%, a reguly nie sprawdzono w przod. Kandydat puszczony na PRÓBĘ NA ŻYWO od 2026-12-21 (`src/backtest/trial.py`): drugi papierowy portfel obok starego, ta sama wielkość pozycji i koszty, inny tylko kierunek; nic sprzed daty startu nie jest wyceniane. Stary robot zostaje i nadal jest oficjalną odpowiedzią projektu. Testy 453 -> 474, wszystkie zielone.
2026-12-20 (2) — usunięte z projektu Vercel `mycripto` trzy nieużywane zmienne (FRED + 2 klucze giełdy); strona nadal 200, dane z 2026-12-20. Vercel nic nie buduje (`buildCommand: ""`), więc kluczy nie czytał.
2026-12-20 — sprawdzone na żywo: chmura działa (przebudowa i tik robota z 2026-12-20), strona ma dane z dziś; ramka na quasipi.tech/btc 900 → 1558 px (EN) → 1527 px (PL) — poprawka 46a0a08 potwierdzona.
2026-12-17 — poprawka wysokości ramki (mierzy treść, nie scrollHeight; sprawdzone w przeglądarce: 3000→1558, PL 1527); komentarz w `lab.yml` o hostingu Vercel. GitHub Pages wciąż włączone — czeka na wyłączenie (Settings → Pages).
2026-10-02 — przeniesienie strony na Vercel (`mycripto`), domena mycripto.vercel.app, `lab-state` nie buduje się na Vercel.

## Otwarte pytania do użytkownika
- Czy odsłonić /btc na quasipi.tech (usunąć `noindex`, dodać do menu)?
- Klucze giełdy (`EXCHANGE_API_KEY`/`SECRET`) zdjęte z Vercel, ale NIE unieważnione u giełdy — jeśli nigdzie nie są potrzebne, wygeneruj nowe / skasuj stare w panelu giełdy.

## Znane problemy
- Brak `PLAN.md`, `docs/DECYZJE.md`, `scripts/weryfikuj.ps1` ze standardu GM — testy: `test.cmd` / `pytest`.
