const grid = document.querySelector('.grid');
const gridSize = document.querySelector('.grid_size');
const dice = document.querySelector('#dice');
const opponentStatus = document.querySelector('.opponent_status');
const opponentLists = {
    algorithms: document.querySelector('#algorithm-opponents'),
    ai: document.querySelector('#ai-opponents'),
};

const selectableCell = '.cell:not(:disabled)';
let selectedSize;
let opponentRequest;

const getCellSize = (cell) => ({
    rows: Number(cell.dataset.row),
    cols: Number(cell.dataset.col),
});

const highlightSize = ({ rows, cols }) => {
    grid.querySelectorAll('.cell').forEach((item) => {
        const row = Number(item.dataset.row);
        const col = Number(item.dataset.col);

        item.classList.toggle('active', row <= rows && col <= cols);
    });
};

const selectField = (cell) => {
    grid.querySelector('[aria-pressed="true"]').setAttribute('aria-pressed', 'false');
    cell.setAttribute('aria-pressed', 'true');
    selectedSize = getCellSize(cell);
    highlightSize(selectedSize);
    gridSize.textContent = `${selectedSize.rows} × ${selectedSize.cols}`;
};

const loadOpponents = async () => {
    opponentRequest?.abort();
    opponentRequest = new AbortController();
    const { signal } = opponentRequest;

    const { rows, cols } = selectedSize;
    const diceSides = dice.value;
    const params = {
        field_columns: cols,
        field_rows: rows,
        dice_sides: diceSides,
    };

    for (const list of Object.values(opponentLists)) list.replaceChildren();
    opponentStatus.textContent = 'Загрузка соперников…';

    try {
        const { data: opponents } = await apiRequest({ url: '/get_field_opponents', params, signal });
        if (signal.aborted) return;

        for (const [category, list] of Object.entries(opponentLists)) {
            for (const opponent of opponents[category]) {
                const gameParams = new URLSearchParams({
                    rows,
                    columns: cols,
                    diceDimensions: diceSides,
                    model: opponent.value,
                    opponentTitle: opponent.interface_title,
                });
                const link = document.createElement('a');
                link.href = `game.html?${gameParams}`;
                link.textContent = opponent.interface_title;

                const item = document.createElement('li');
                item.append(link);
                list.append(item);
            }
        }

        opponentStatus.textContent = opponents.algorithms.length || opponents.ai.length
            ? ''
            : 'Для этого поля нет доступных соперников.';
    } catch {
        if (!signal.aborted) opponentStatus.textContent = 'Не удалось загрузить соперников.';
    }
};

grid.addEventListener('pointerover', (event) => {
    if (event.pointerType !== 'mouse') return;

    const cell = event.target.closest(selectableCell);
    highlightSize(cell ? getCellSize(cell) : selectedSize);
});

grid.addEventListener('pointerleave', () => highlightSize(selectedSize));

grid.addEventListener('click', (event) => {
    const cell = event.target.closest(selectableCell);
    if (!cell) return;

    selectField(cell);
    loadOpponents();
});

dice.addEventListener('change', loadOpponents);

const setupParams = new URLSearchParams(window.location.search);
const initialRows = setupParams.get('rows');
const initialColumns = setupParams.get('columns');
const initialCell = Array.from(grid.querySelectorAll(selectableCell)).find(
    (cell) => cell.dataset.row === initialRows && cell.dataset.col === initialColumns,
) ?? grid.querySelector('[aria-pressed="true"]');
selectField(initialCell);

const initialDice = setupParams.get('diceDimensions');
const diceOption = Array.from(dice.options).find((option) => option.value === initialDice);
dice.value = (diceOption ?? dice.querySelector('[selected]')).value;

loadOpponents();
