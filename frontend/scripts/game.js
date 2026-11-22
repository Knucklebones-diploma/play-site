const roll_dice = () => Math.ceil(Math.random() * 6)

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

const getRandomField = () => {
    const field = Array(9).fill('*')
    const length = Math.floor(Math.random() * 10)

    for (let i = 0; i < length; i++) {
        field[i] = Math.floor(Math.random() * 6) + 1
    }

    return [
        field.slice(0, 3).join(''),
        field.slice(3, 6).join(''),
        field.slice(6, 9).join('')
    ].join('.')
}

const getMockedScores = () => Array(3).fill(Math.round(Math.random() * 10))

const getMockFieldResponse = (field1, field2, player) => ({
    fields: [
        player === 0 ? field1 : getRandomField(),
        player === 1 ? field2 : getRandomField(),
    ],
    scores: [
       getMockedScores(),
       getMockedScores(),
    ],
    winner: undefined,
})

const getAiMove = (field1, field2) => new Promise(resolve => {
    setTimeout(() => resolve(getMockFieldResponse(field1, field2, 0)), 1000)
})


const applyNewField = (player, newField) => {
    const columns = newField.split('.').map(item => {
        // mirroring field for opponent
        if (player === 0) return item.split('').reverse()

        return item.split('')
    }).flat()
    const playerClass = player === 0 ? 'opponent_field' : 'my_field'

    const cells = document.querySelectorAll(`.game_field.${playerClass} .dice`)
    for (const columnIndex in columns) {
        if (columns[columnIndex] === '*') continue
        cells[columnIndex].setAttribute('data-value', columns[columnIndex])
    }
}

const requestFieldMove = (diceRoll, column, field1, field2, player = 1) => new Promise(resolve => {
    setTimeout(() => resolve(getMockFieldResponse(field1, field2, player)), 1000)
})

const handlePlayerColumnSelect = (event, myField) => {
    const column = event.target.closest('.column');

    if (!column || !myField.contains(column)) return;

    const columns = [...myField.querySelectorAll('.column')];
    return columns.indexOf(column)
}

const changeHeaderMoveText = (playerMove) => {
    const header = document.querySelector('.header')
    header.innerHTML = playerMove === 0 ? "Opponent's move": "Your's move"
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
    moveResult.fields.forEach((field) => applyNewField(player, field))
    removeDiceRoll(playerMove)
    changeSums(moveResult.scores)
    nextPlayerMove()
}

const handlePlayerMove = (diceRoll, field1, field2, myField) => async (event) => {
    const selectedColumn = handlePlayerColumnSelect(event, myField)

    const moveResult = await requestFieldMove(diceRoll, selectedColumn, field1, field2, selectedColumn)
    applyMove(1, moveResult)
    handleTwoPlayersMove(moveResult.fields[0], moveResult.fields[1])
}

const handleTwoPlayersMove = async (field1, field2) => {
    let diceRoll = roll_dice()
    displayDiceRoll(playerMove, diceRoll)
    const aiMoveResult = await getAiMove(field1, field2)
    field1 = aiMoveResult.fields[0]
    field2 = aiMoveResult.fields[1]
    applyMove(0, aiMoveResult)
    diceRoll = roll_dice()
    displayDiceRoll(playerMove, diceRoll)
    const myFieldSelector = document.querySelector('.my_field')
    myFieldSelector.addEventListener('click', handlePlayerMove(diceRoll, field1, field2, myFieldSelector), {once: true})
}

const main = () => {
    let field1 = '***.***.***'
    let field2 = '***.***.***'

    handleTwoPlayersMove(field1, field2)
}

main()
