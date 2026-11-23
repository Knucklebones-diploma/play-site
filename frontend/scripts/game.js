axios.defaults.baseURL = 'http://127.0.0.1:8000/'

const params = new URLSearchParams(window.location.search);

const config = {
    rows: Number(params.get('rows')) || 3,
    columns: Number(params.get('columns')) || 3,
    diceDimensions: Number(params.get('diceDimensions')) || 6,
    model: params.get('model') || 'easy'
};

const roll_dice = () => Math.ceil(Math.random() * config.diceDimensions)

const displayDiceRoll = (player_move, dice_result) => {
    const playerClass = player_move === 0 ? 'opponent' : 'my'
    const block = document.querySelector(`.rolled_dice.${playerClass}`)
    if (!block) return

    if (dice_result) {
        block.setAttribute('data-value', dice_result)
    } else {
        block.removeAttribute('data-value')
    }
}

const removeDiceRoll = (player_move) => displayDiceRoll(player_move, undefined)


let playerMove = 0

const getAiMove = async (diceRoll, field1, field2) => {
    const request = await axios.get('/make_ai_move', {
        params: {
            dice: diceRoll,
            field1: field1,
            field2: field2,
            model: config.model
        }
    })
    await new Promise(resolve => setTimeout(() => resolve(), 1000))
    return request.data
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

const requestFieldMove = async (diceRoll, column, field1, field2, player = 1) => {
    const request = await axios.post('/make_move', {
        dice: diceRoll,
        column,
        field1,
        field2
    })

    return request.data
}

const getClickedColumn = (event, myField) => {
    const column = event.target.closest('.column');

    if (!column || !myField.contains(column)) return;

    const columns = [...myField.querySelectorAll('.column')];
    return columns.indexOf(column)
}

const changeHeaderMoveText = (playerMove) => {
    const header = document.querySelector('.header')
    header.innerHTML = playerMove === 0 ? "Opponent's move" : "Your's move"
}

const changeSums = (sums) => {
    const sumTexts = document.querySelectorAll('.column_score')
    sums.flat().forEach((value, index) => sumTexts[index].innerHTML = value)

    const sumResultTexts = document.querySelectorAll('.sum_result_text')
    sumResultTexts.forEach((textNode, index) => textNode.innerHTML = sums[index].reduce((acc, currentValue) => acc + currentValue, 0))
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

const displayWinner = (winner) => {
    window.location.href = `/winner?won=${winner}`
}

const updateAvailableMoves = (availableMoves) => {
    const totalMoves = Array.from({length: 3}, (_, i) => i)
    available_moves = availableMoves
    const unavailableMoves = totalMoves.filter((_, index) => !available_moves.includes(index))

    const columnBlocks = document.querySelectorAll('.my_field .column')

    available_moves.forEach((index) => columnBlocks[index].classList.remove('unavailable'))
    unavailableMoves.forEach((index) => columnBlocks[index].classList.add('unavailable'))
}

async function handleFieldClick(event) {
    if (!playerMoveData) return
    const myFieldSelector = document.querySelector('.my_field')
    const selectedColumn = getClickedColumn(event, myFieldSelector)
    if (!available_moves.includes(selectedColumn)) return

    const diceRoll = playerMoveData.diceRoll
    const field1 = playerMoveData.field1
    const field2 = playerMoveData.field2
    playerMoveData = null

    const moveResult = await requestFieldMove(diceRoll, selectedColumn, field1, field2, selectedColumn)
    updateAvailableMoves(moveResult.available_moves)
    applyMove(1, moveResult)

    if (moveResult.winner) {
        displayWinner(moveResult.winner)
        return
    }

    handleTwoPlayersMove(moveResult.fields[0], moveResult.fields[1])
}

const handleTwoPlayersMove = async (field1, field2) => {
    let diceRoll = roll_dice()
    displayDiceRoll(playerMove, diceRoll)
    const aiMoveResult = await getAiMove(diceRoll, field1, field2)
    field1 = aiMoveResult.fields[0]
    field2 = aiMoveResult.fields[1]
    updateAvailableMoves(aiMoveResult.available_moves)
    applyMove(0, aiMoveResult)

    if (aiMoveResult.winner) {
        displayWinner(aiMoveResult.winner)
        return
    }

    diceRoll = roll_dice()
    displayDiceRoll(playerMove, diceRoll)
    playerMoveData = {
        diceRoll,
        field1,
        field2
    }
}

var playerMoveData = null
var available_moves = null

const main = () => {
    const myFieldSelector = document.querySelector('.my_field')
    myFieldSelector.addEventListener('click', handleFieldClick)

    let field1 = '***.***.***'
    let field2 = '***.***.***'

    handleTwoPlayersMove(field1, field2)
}

main()
