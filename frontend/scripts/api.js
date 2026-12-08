const apiClient = axios.create({
    baseURL: 'https://interatomic-raeann-misformed.ngrok-free.dev',
    timeout: 1000,
    transitional: { clarifyTimeoutError: true },
});

class ApiRetriesExhaustedError extends Error {}

const apiRequest = async (options) => {
    const maxRetries = 5;
    for (let retry = 0; ; retry++) {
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
};
