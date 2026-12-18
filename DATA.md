ДЗ 2

Поликарпов Дмитрий Михайлович

Архив
Используется датасет Дзена (zen_dataset.tar.gz) из материалов курса (ссылка битая,
но всем пофиг).

.gitignore не добавлял, так как грузил через github

Подготовка данных
1. Распакуй архив zen_dataset.tar.gz в папку hw2/zen_dataset/ рядом с experiment.ipynb. Внутри должны лежать файлы user_ratings.gz, item_meta.gz и item_counts.csv.
2. Установи зависимости: pip install -r requirements.txt.
3. Запусти все ячейки в experiments.ipynb сверху вниз (SEED = 141).
4. Сами данные и кэши (zen_dataset/, catboost_info/) исключены через .gitignore и в репозиторий не загружаются.
