const params = new URLSearchParams(window.location.search);

const config = {
    field_rows: Number(params.get('rows') ?? 3),
    field_columns: Number(params.get('columns') ?? 3),
    dice_sides: Number(params.get('diceDimensions') ?? 6),
};
const model = Number(params.get('model'));
let opponentName = '';

const roll_dice = () => Math.floor(Math.random() * config.dice_sides) + 1

const displayDiceRoll = (player_move, dice_result) => {
    const playerClass = player_move === 0 ? 'opponent' : 'my'
    const block = document.querySelector(`.rolled_dice.${playerClass}`)
    if (!block) return

    if (dice_result) {
        block.setAttribute('data-value', dice_result)
        block.setAttribute('aria-label', `Бросок: ${dice_result}`)
    } else {
        block.removeAttribute('data-value')
        block.removeAttribute('aria-label')
    }
}

const removeDiceRoll = (player_move) => displayDiceRoll(player_move, undefined)


let playerMove = 0

const requestMoveWithRetry = async (sendRequest) => {
    const maxRetries = 3
    const options = {
        timeout: 10_000,
        transitional: { clarifyTimeoutError: true }
    }

    for (let retry = 0; retry <= maxRetries; retry++) {
        try {
            const { data } = await sendRequest(options)
            return data
        } catch (error) {
            if (retry === maxRetries) {
                document.querySelector('.header').textContent = 'Ошибка сервера, попробуйте позже'
            }
            if (error?.code !== 'ETIMEDOUT') break
        }
    }

    return null
}

const getAiMove = (diceRoll, field1, field2) => {
    return requestMoveWithRetry(options => axios.get('/make_ai_move', {
        ...options,
        params: {
            ...config,
            dice: diceRoll,
            field1: field1,
            field2: field2,
            model
        }
    }))
}

const applyNewField = (player, newField) => {
    const columns = newField.split('.').map(item => {
        // mirroring field for opponent
        if (player === 0) return item.split('').reverse()

        return item.split('')
    }).flat()
    const playerClass = player === 0 ? 'opponent_field' : 'my_field'

    const cells = document.querySelectorAll(`.game_field.${playerClass} .dice`)
    for (const columnIndex in columns) {
        if (columns[columnIndex] === '*') {
            cells[columnIndex].removeAttribute('data-value')
            continue
        }
        cells[columnIndex].setAttribute('data-value', columns[columnIndex])
    }
}

const requestFieldMove = (diceRoll, column, field1, field2) => {
    const move = {
        ...config,
        dice: diceRoll,
        column,
        field1,
        field2
    }

    return requestMoveWithRetry(options => axios.post('/make_move', move, options))
}

const getClickedColumn = (event, myField) => {
    const column = event.target.closest('.column');

    if (!column || !myField.contains(column)) return;

    const columns = [...myField.querySelectorAll('.column')];
    return columns.indexOf(column)
}

const changeHeaderMoveText = (playerMove) => {
    const header = document.querySelector('.header')
    header.textContent = playerMove === 0 ? 'Ход соперника' : 'Ваш ход'
}

const getScoreTotals = (scores) => scores.map((columns) => columns.reduce((total, score) => total + score, 0))

const changeSums = (scores) => {
    const sumTexts = document.querySelectorAll('.column_score')
    scores.flat().forEach((value, index) => sumTexts[index].textContent = value)

    const sumResultTexts = document.querySelectorAll('.sum_result_text')
    getScoreTotals(scores).forEach((total, index) => sumResultTexts[index].textContent = total)
}

const nextPlayerMove = () => {
    playerMove = (playerMove + 1) % 2
    changeHeaderMoveText(playerMove)
}

const applyMove = (player, moveResult) => {
    moveResult.fields.forEach((field, index) => applyNewField(index, field))
    removeDiceRoll(playerMove)
    changeSums(moveResult.scores)
    nextPlayerMove()
}

const displayWinner = ({ winner, scores }) => {
    const [opponentScore, playerScore] = getScoreTotals(scores)
    const resultParams = new URLSearchParams({
        won: winner,
        playerScore: String(playerScore),
        opponentScore: String(opponentScore),
        rows: config.field_rows,
        columns: config.field_columns,
        diceDimensions: config.dice_sides,
        opponentTitle: opponentName
    })
    window.location.href = `winner.html?${resultParams}`
}

const updateAvailableMoves = (availableMoves) => {
    const totalMoves = Array.from({length: config.field_columns}, (_, i) => i)
    available_moves = availableMoves
    const unavailableMoves = totalMoves.filter((_, index) => !available_moves.includes(index))

    const columnBlocks = document.querySelectorAll('.my_field .column')

    available_moves.forEach((index) => columnBlocks[index].classList.remove('unavailable'))
    unavailableMoves.forEach((index) => columnBlocks[index].classList.add('unavailable'))
}

const syncPlayerColumnControls = () => {
    document.querySelectorAll('.my_field .column').forEach((column) => {
        column.setAttribute('aria-disabled', playerMoveData === null || column.classList.contains('unavailable'))
    })
}

async function handleFieldClick(event) {
    if (!playerMoveData) return
    const myFieldSelector = document.querySelector('.my_field')
    const selectedColumn = getClickedColumn(event, myFieldSelector)
    if (!available_moves.includes(selectedColumn)) return

    const moveData = playerMoveData
    const { diceRoll, field1, field2 } = moveData
    playerMoveData = null
    syncPlayerColumnControls()
    changeHeaderMoveText(playerMove)

    const moveResult = await requestFieldMove(diceRoll, selectedColumn, field1, field2)
    if (moveResult === null) {
        playerMoveData = moveData
        syncPlayerColumnControls()
        return
    }

    updateAvailableMoves(moveResult.available_moves)
    applyMove(1, moveResult)

    if (moveResult.winner) {
        displayWinner(moveResult)
        return
    }

    await handleTwoPlayersMove(moveResult.fields[0], moveResult.fields[1])
}

const handleTwoPlayersMove = async (field1, field2) => {
    let diceRoll = roll_dice()
    displayDiceRoll(playerMove, diceRoll)
    const aiMoveResult = await getAiMove(diceRoll, field1, field2)
    if (aiMoveResult === null) return

    await new Promise(resolve => setTimeout(resolve, 1000))
    field1 = aiMoveResult.fields[0]
    field2 = aiMoveResult.fields[1]
    updateAvailableMoves(aiMoveResult.available_moves)
    applyMove(0, aiMoveResult)

    if (aiMoveResult.winner) {
        displayWinner(aiMoveResult)
        return
    }

    diceRoll = roll_dice()
    displayDiceRoll(playerMove, diceRoll)
    playerMoveData = {
        diceRoll,
        field1,
        field2
    }
    syncPlayerColumnControls()
}

var playerMoveData = null
var available_moves = null

const renderField = (field, scoreBelow = false) => {
    const columnTemplate = document.querySelector('#field-column').content.firstElementChild
    const cellTemplate = document.querySelector('#field-cell').content.firstElementChild
    const isPlayerField = field.classList.contains('my_field')

    for (let col = 0; col < config.field_columns; col++) {
        const columnWrapper = columnTemplate.cloneNode(true)
        let column = columnWrapper.querySelector('.column')

        if (isPlayerField) {
            const button = document.createElement('button')
            button.type = 'button'
            button.className = column.className
            button.setAttribute('aria-label', `Столбец ${col + 1}`)
            button.setAttribute('aria-disabled', 'true')
            column.replaceWith(button)
            column = button
        }

        for (let row = 0; row < config.field_rows; row++) {
            column.append(cellTemplate.cloneNode(true))
        }

        if (scoreBelow) columnWrapper.append(columnWrapper.querySelector('.column_score'))
        field.append(columnWrapper)
    }
}

const main = async () => {
    const header = document.querySelector('.header')
    header.textContent = 'Загрузка игры…'

    try {
        const { data: opponents } = await axios.get('/get_field_opponents', { params: config })
        const opponent = [...opponents.algorithms, ...opponents.ai].find(option => option.value === model)
        if (!opponent) {
            header.textContent = 'Этот соперник недоступен для выбранного поля.'
            return
        }

        opponentName = opponent.interface_title?.trim() || params.get('opponentTitle')?.trim() || ''
        document.getElementById('opponent-name').textContent = opponentName

        const myField = document.querySelector('.my_field')
        renderField(myField)
        renderField(document.querySelector('.opponent_field'), true)
        myField.addEventListener('click', handleFieldClick)
        changeHeaderMoveText(playerMove)

        const emptyColumn = '*'.repeat(config.field_rows)
        const emptyField = Array(config.field_columns).fill(emptyColumn).join('.')
        await handleTwoPlayersMove(emptyField, emptyField)
    } catch {
        header.textContent = 'Не удалось начать игру.'
    }
}

main()
