const grid = document.querySelector('.grid');
const gridSize = document.querySelector('.grid_size');
const dice = document.querySelector('#dice');
const opponentStatus = document.querySelector('.opponent_status');
const opponentLists = {
    algorithms: document.querySelector('#algorithm-opponents'),
    ai: document.querySelector('#ai-opponents'),
};

let selectedSize = { rows: 3, cols: 3 };
let opponentRequest;

const getCellSize = (event) => {
    const cell = event.target.closest('.cell');
    if (!cell) return null;

    const rows = Number(cell.dataset.row);
    const cols = Number(cell.dataset.col);

    return rows === 1 && cols === 1 ? null : { rows, cols };
};

const highlightSize = ({ rows, cols }) => {
    grid.querySelectorAll('.cell').forEach((item) => {
        const row = Number(item.dataset.row);
        const col = Number(item.dataset.col);

        item.classList.toggle('active', row <= rows && col <= cols);
    });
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
        const { data: opponents } = await axios.get('/get_field_opponents', { params, signal });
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
    if (event.pointerType === 'mouse') highlightSize(getCellSize(event) ?? selectedSize);
});

grid.addEventListener('pointerleave', () => highlightSize(selectedSize));

grid.addEventListener('click', (event) => {
    const size = getCellSize(event);
    if (!size) return;

    grid.querySelector('[aria-pressed="true"]').setAttribute('aria-pressed', 'false');
    event.target.closest('.cell').setAttribute('aria-pressed', 'true');
    selectedSize = size;
    highlightSize(selectedSize);
    gridSize.textContent = `${size.rows} × ${size.cols}`;
    loadOpponents();
});

dice.addEventListener('change', loadOpponents);

highlightSize(selectedSize);
loadOpponents();
