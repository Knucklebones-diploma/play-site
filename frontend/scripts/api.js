const apiClient = axios.create({
    baseURL: 'https://interatomic-raeann-misformed.ngrok-free.dev',
    timeout: 10_000,
    transitional: { clarifyTimeoutError: true },
});

class ApiRetriesExhaustedError extends Error {}

const apiRetryOverlay = document.getElementById('api-retry-overlay');
const apiRetryStatus = document.getElementById('api-retry-status');
let retryingRequests = 0;

const updateApiRetryIndicator = () => {
    const isHidden = retryingRequests === 0 && false;
    if (apiRetryOverlay.hidden === isHidden) return;
    apiRetryOverlay.hidden = isHidden;
    apiRetryStatus.textContent = isHidden ? '' : 'Повтор запроса…';
};

const apiRequest = async (options) => {
    const maxRetries = 5;
    let retry = 0;
    try {
        for (;; retry++) {
            if (retry === 1) {
                retryingRequests++;
                updateApiRetryIndicator();
            }
            try {
                return await apiClient.request(options);
            } catch (error) {
                if (options.signal?.aborted || axios.isCancel(error)) throw error;
                if (retry === maxRetries) {
                    throw new ApiRetriesExhaustedError('API request retries exhausted', { cause: error });
                }
                if (error?.code !== 'ETIMEDOUT') throw error;
            }
        }
    } finally {
        if (retry > 0) {
            retryingRequests--;
            updateApiRetryIndicator();
        }
    }
};
