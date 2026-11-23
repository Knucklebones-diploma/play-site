const grid = document.querySelector('.grid');
const gridSize = document.querySelector('.grid_size');

let selectedSize = { rows: 2, cols: 2 };

grid.addEventListener('mouseover', (event) => {
    const cell = event.target.closest('.cell');

    if (!cell) return;

    const row = Number(cell.dataset.row);
    const col = Number(cell.dataset.col);

    const isNotAllowed = row === 1 && col === 1;

    if (isNotAllowed) return;

    selectedSize = { rows: row, cols: col };

    grid.querySelectorAll('.cell').forEach((item) => {
        const itemRow = Number(item.dataset.row);
        const itemCol = Number(item.dataset.col);

        item.classList.toggle(
            'active',
            itemRow <= row && itemCol <= col
        );
    });

    gridSize.textContent = `${row} × ${col}`;
});

grid.addEventListener('click', () => {
    if (selectedSize.rows === 1 && selectedSize.cols === 1) return;

    console.log('Selected size:', selectedSize);
});