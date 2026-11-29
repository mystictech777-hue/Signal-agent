# Signal Agent (хмара) — запуск без ПК, сигнали в Telegram

1. Telegram: у @BotFather → /newbot → скопіюй TOKEN. Напиши боту будь-що, відкрий
   https://api.telegram.org/bot<TOKEN>/getUpdates і візьми chat.id.
2. GitHub: створи репозиторій (public — безкоштовні хвилини без ліміту), завантаж ВСІ файли з цієї папки
   (включно з папкою .github).
3. Settings → Secrets and variables → Actions → New secret: TELEGRAM_TOKEN і TELEGRAM_CHAT_ID.
4. Actions → signals → Run workflow (перший ручний запуск). Далі працює сам кожні ~15 хв.
5. Тест Telegram: локально `python cloud_run.py --test` з заданими змінними, або дивись лог запуску.

Налаштування: symbols.json (список інструментів), MIN_GRADE у signals.yml (B / A / A+).
Private-репозиторій має ліміт 2000 хв/міс: зміни cron на "*/30 * * * *" (але тоді можна пропустити свіжий BOS).
GitHub може вимкнути розклад після 60 днів без активності репозиторію — тоді увімкни вручну в Actions.
